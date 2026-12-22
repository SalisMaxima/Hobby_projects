"""Stage 3: OpenAI-compatible local LLM polishing (munin-qwen3.5-9B) & QA guardrails."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from .config import load_manifest, save_manifest
from .models import (
    Block,
    FewShotFile,
    GlossaryFile,
    LlmConfig,
    PipelineConfig,
    QaConfig,
    QAReport,
)
from .utils import (
    atomic_write_json,
    atomic_write_text,
    count_words,
    detect_repetition_loop,
    format_timestamp_mmss,
    sha256_text,
    tokenize_normalized,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:18|19|20)\d{2}\b")
_ANCHOR_RE = re.compile(r"<!--\s*(?:\d+:)?\d{2}:\d{2}\s*-->")

LlmCallFn = Callable[[str, str, float], str]


def load_system_prompt(workspace: Path) -> str:
    path = workspace / "prompts" / "system_danish.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `interview-pipe init` first.")
    return path.read_text(encoding="utf-8").strip()


def load_glossary(workspace: Path) -> GlossaryFile:
    path = workspace / "prompts" / "glossary.yaml"
    if not path.exists():
        return GlossaryFile()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return GlossaryFile.model_validate(raw)


def load_few_shot(workspace: Path) -> FewShotFile:
    path = workspace / "prompts" / "few_shot.yaml"
    if not path.exists():
        return FewShotFile()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return FewShotFile.model_validate(raw)


def compute_prompt_hash(
    system_prompt: str,
    glossary: GlossaryFile,
    few_shot: FewShotFile,
    model_id: str,
) -> str:
    """Compute a deterministic fingerprint covering prompt, glossary, few-shot, and model ID."""
    payload = json.dumps(
        {
            "system_prompt": system_prompt.strip(),
            "glossary": glossary.model_dump(),
            "few_shot": few_shot.model_dump(),
            "model": model_id,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return sha256_text(payload)


def render_system_prompt(
    system_prompt: str,
    glossary: GlossaryFile,
    few_shot: FewShotFile,
) -> str:
    """Combine base Danish prompt, structured glossary, and few-shot examples."""
    parts = [system_prompt.strip()]

    if glossary.entries:
        g_lines = ["## Ordliste (kendte navne, steder og udtryk – brug præcis stavning)"]
        for entry in glossary.entries:
            line = f"- **{entry.canonical}**"
            meta: list[str] = []
            if entry.category:
                meta.append(entry.category)
            if entry.misheard_as:
                aliases = ", ".join(f'"{a}"' for a in entry.misheard_as)
                meta.append(f"ofte fejlhørt som: {aliases}")
            if entry.notes:
                meta.append(entry.notes)
            if meta:
                line += f" ({'; '.join(meta)})"
            g_lines.append(line)
        parts.append("\n".join(g_lines))

    if few_shot.examples:
        ex_lines = ["## Eksempler på ønsket redigering"]
        for idx, ex in enumerate(few_shot.examples[:8], start=1):
            ex_lines.append(f"Eksempel {idx}:")
            ex_lines.append(f"Før: {ex.raw.strip()}")
            ex_lines.append(f"Efter: {ex.polished.strip()}")
            if ex.note:
                ex_lines.append(f"({ex.note.strip()})")
        parts.append("\n".join(ex_lines))

    return "\n\n".join(parts)


def render_user_prompt(
    block: Block,
    prev_context: str = "",
    disagreement_threshold: float = 0.85,
) -> str:
    """Build user prompt with optional read-only previous context and dual-ASR hints."""
    sections: list[str] = []
    if prev_context.strip():
        sections.append(
            "<previous_context>\n"
            f"{prev_context.strip()}\n"
            "</previous_context>\n"
            "(Kun til sammenhæng – gentag eller opsummér IKKE indholdet i <previous_context>.)"
        )

    lines: list[str] = ["Rens følgende interviewuddrag og bevar tidsankre som `<!-- MM:SS -->`:"]
    for u in block.utterances:
        ts = format_timestamp_mmss(u.start_ms)
        spk = f"{u.speaker}: " if u.speaker else ""
        line = f"[{ts}] {spk}{u.text.strip()}"
        if (
            u.secondary_text
            and u.agreement_score is not None
            and u.agreement_score < disagreement_threshold
        ):
            line += f" [ALT: {u.secondary_text.strip()}]"
        lines.append(line)

    sections.append("\n".join(lines))
    return "\n\n".join(sections)


def strip_thinking_tags(text: str) -> tuple[str, bool]:
    """Strip any leaked <think>...</think> blocks emitted by Qwen3.5."""
    leaked = False
    cleaned = text
    if _THINK_BLOCK_RE.search(cleaned):
        leaked = True
        cleaned = _THINK_BLOCK_RE.sub("", cleaned)
    if _THINK_OPEN_RE.search(cleaned):
        leaked = True
        cleaned = _THINK_OPEN_RE.sub("", cleaned)
    return cleaned.strip(), leaked


def _extract_last_sentence(text: str) -> str:
    without_comments = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL).strip()
    if not without_comments:
        return ""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", without_comments) if p.strip()]
    return parts[-1] if parts else without_comments


def _extract_first_sentence(text: str) -> str:
    without_comments = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL).strip()
    if not without_comments:
        return ""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", without_comments) if p.strip()]
    return parts[0] if parts else without_comments


def _detect_context_bleed(prev_context: str, polished_md: str) -> bool:
    if not prev_context.strip() or not polished_md.strip():
        return False
    prev_toks = tokenize_normalized(_extract_last_sentence(prev_context))
    first_toks = tokenize_normalized(_extract_first_sentence(polished_md))
    if len(prev_toks) < 6 or len(first_toks) < 6:
        return False
    prefix = prev_toks[:8]
    return first_toks[: len(prefix)] == prefix


def evaluate_qa(
    block: Block,
    polished_md: str,
    prev_context: str,
    prompt_hash: str,
    model_id: str,
    qa_cfg: QaConfig,
    thinking_leaked: bool = False,
) -> QAReport:
    """Run automated anti-omission, anti-hallucination, and formatting QA checks."""
    raw_text = " ".join(u.text for u in block.utterances)
    raw_words = count_words(raw_text)
    polished_words = count_words(polished_md)
    word_ratio = round(polished_words / max(1, raw_words), 3)

    flags: list[str] = []
    if word_ratio < qa_cfg.min_word_ratio:
        flags.append("possible_omission")
    elif word_ratio > qa_cfg.max_word_ratio:
        flags.append("possible_hallucination")

    missing_years: list[str] = []
    if qa_cfg.check_years:
        raw_years = sorted(set(_YEAR_RE.findall(raw_text)))
        polished_years = set(_YEAR_RE.findall(polished_md))
        missing_years = [y for y in raw_years if y not in polished_years]
        if missing_years:
            flags.append("dropped_year")

    rep_phrase = detect_repetition_loop(polished_md, min_ngram=5, max_ngram=10, min_repeats=3)
    if rep_phrase:
        flags.append("llm_repetition_loop")

    has_anchors = bool(_ANCHOR_RE.search(polished_md))
    if not has_anchors:
        flags.append("missing_anchors")

    context_bleed = False
    if qa_cfg.check_context_bleed and _detect_context_bleed(prev_context, polished_md):
        context_bleed = True
        flags.append("context_bleed")

    if thinking_leaked:
        flags.append("thinking_leaked")

    uncertainty_count = polished_md.count("[?]")

    return QAReport(
        block_id=block.block_id,
        prompt_hash=prompt_hash,
        model=model_id,
        raw_words=raw_words,
        polished_words=polished_words,
        word_ratio=word_ratio,
        missing_years=missing_years,
        uncertainty_count=uncertainty_count,
        has_anchors=has_anchors,
        context_bleed=context_bleed,
        thinking_leaked=thinking_leaked,
        repetition_warning=rep_phrase,
        flags=flags,
        passed=len(flags) == 0,
    )


def call_openai_chat(
    cfg: LlmConfig,
    system_msg: str,
    user_msg: str,
    frequency_penalty: float = 0.0,
) -> str:
    """Call an OpenAI-compatible /v1/chat/completions endpoint with retries and timeouts."""
    url = f"{cfg.base_url.rstrip('/')}/chat/completions"
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "max_tokens": cfg.max_tokens,
        "stream": False,
    }
    if frequency_penalty > 0.0:
        payload["frequency_penalty"] = frequency_penalty

    if cfg.disable_thinking:
        if cfg.is_ollama:
            payload["think"] = False
        else:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

    if cfg.is_ollama:
        payload["options"] = {"num_ctx": cfg.num_ctx, "temperature": cfg.temperature}

    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None

    for attempt in range(1, max(1, cfg.max_retries) + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in LLM response: {data}")
            message = choices[0].get("message") or {}
            content = message.get("content")
            if content is None:
                raise RuntimeError(f"Missing message.content in LLM response: {data}")
            return str(content)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if 400 <= exc.code < 500 and exc.code != 429:
                raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc

        if attempt < cfg.max_retries:
            time.sleep(min(2**attempt, 10))

    raise RuntimeError(f"LLM request to {url} failed after {cfg.max_retries} attempts: {last_err}")


def _extract_prev_polished_tail(prev_md: str, max_sentences: int = 3) -> str:
    clean = re.sub(r"<!--.*?-->", " ", prev_md, flags=re.DOTALL).strip()
    if not clean:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    return " ".join(sentences[-max_sentences:])


def run_polish(
    workspace: Path,
    cfg: PipelineConfig,
    repolish_stale: bool = False,
    target_block: str | None = None,
    llm_call_fn: LlmCallFn | None = None,
) -> list[QAReport]:
    """Polish blocks with munin-qwen3.5-9B, preserving reviewed files and running QA."""
    blocks_dir = workspace / "blocks"
    block_files = sorted(blocks_dir.glob("block_*.json"))
    if not block_files:
        raise FileNotFoundError(
            f"No block JSON files found in {blocks_dir}. Run `interview-pipe transcribe` first."
        )

    base_prompt = load_system_prompt(workspace)
    glossary = load_glossary(workspace)
    few_shot = load_few_shot(workspace)
    prompt_hash = compute_prompt_hash(base_prompt, glossary, few_shot, cfg.llm.model)
    system_msg = render_system_prompt(base_prompt, glossary, few_shot)

    call_fn: LlmCallFn = llm_call_fn or (
        lambda sys_m, usr_m, freq_pen: call_openai_chat(
            cfg.llm, sys_m, usr_m, frequency_penalty=freq_pen
        )
    )

    polished_dir = workspace / "polished"
    polished_dir.mkdir(parents=True, exist_ok=True)
    review_dir = workspace / "review"

    reports: list[QAReport] = []
    prev_polished_md = ""

    for blk_file in block_files:
        block = Block.model_validate_json(blk_file.read_text(encoding="utf-8"))
        out_md = polished_dir / f"{block.block_id}.md"
        out_qa = polished_dir / f"{block.block_id}.qa.json"
        reviewed_md = review_dir / f"{block.block_id}_final.md"

        if target_block and block.block_id != target_block:
            if out_md.exists():
                prev_polished_md = out_md.read_text(encoding="utf-8")
            continue

        existing_qa: QAReport | None = None
        if out_qa.exists():
            try:
                existing_qa = QAReport.model_validate_json(out_qa.read_text(encoding="utf-8"))
            except ValueError:
                existing_qa = None

        # Decide whether to skip
        is_explicit = target_block == block.block_id
        if not is_explicit and out_md.exists() and out_md.stat().st_size > 0:
            if not repolish_stale:
                if existing_qa:
                    reports.append(existing_qa)
                prev_polished_md = out_md.read_text(encoding="utf-8")
                continue
            # --repolish-stale NEVER touches blocks already reviewed by a human
            if reviewed_md.exists():
                if existing_qa:
                    reports.append(existing_qa)
                prev_polished_md = out_md.read_text(encoding="utf-8")
                continue
            if existing_qa and existing_qa.prompt_hash == prompt_hash:
                reports.append(existing_qa)
                prev_polished_md = out_md.read_text(encoding="utf-8")
                continue

        prev_ctx = (
            _extract_prev_polished_tail(prev_polished_md)
            if prev_polished_md
            else block.prev_context_raw
        )
        user_msg = render_user_prompt(
            block,
            prev_context=prev_ctx,
            disagreement_threshold=cfg.asr.secondary.disagreement_threshold,
        )

        raw_out = call_fn(system_msg, user_msg, 0.0)
        cleaned_md, leaked = strip_thinking_tags(raw_out)
        report = evaluate_qa(
            block=block,
            polished_md=cleaned_md,
            prev_context=prev_ctx,
            prompt_hash=prompt_hash,
            model_id=cfg.llm.model,
            qa_cfg=cfg.qa,
            thinking_leaked=leaked,
        )

        # Retry once with slight frequency_penalty if LLM entered a repetition loop
        if report.repetition_warning:
            retry_out = call_fn(system_msg, user_msg, 0.2)
            retry_cleaned, retry_leaked = strip_thinking_tags(retry_out)
            retry_report = evaluate_qa(
                block=block,
                polished_md=retry_cleaned,
                prev_context=prev_ctx,
                prompt_hash=prompt_hash,
                model_id=cfg.llm.model,
                qa_cfg=cfg.qa,
                thinking_leaked=leaked or retry_leaked,
            )
            if not retry_report.repetition_warning:
                cleaned_md = retry_cleaned
                report = retry_report

        atomic_write_text(out_md, cleaned_md.strip() + "\n")
        atomic_write_json(out_qa, report.model_dump())
        reports.append(report)
        prev_polished_md = cleaned_md

    manifest = load_manifest(workspace)
    manifest.stages["polish"] = {
        "model": cfg.llm.model,
        "prompt_hash": prompt_hash,
        "blocks_processed": len(reports),
        "qa_flagged": sum(1 for r in reports if not r.passed),
    }
    save_manifest(workspace, manifest)
    return reports
