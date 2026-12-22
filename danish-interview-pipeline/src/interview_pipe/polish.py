"""Stage 3: Loopback-only local LLM polishing (munin-qwen3.5-9B) & QA guardrails."""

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

from .config import load_manifest, update_manifest
from .models import (
    Block,
    FewShotFile,
    GlossaryFile,
    LlmConfig,
    Manifest,
    PipelineConfig,
    QaConfig,
    QAReport,
)
from .net import local_urlopen, validate_loopback_url
from .utils import (
    atomic_write_json,
    atomic_write_text,
    count_words,
    detect_repetition_loop,
    format_timestamp_mmss,
    parse_timestamp_to_seconds,
    sha256_text,
    tokenize_normalized,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(?:18|19|20)\d{2}\b")
_ANCHOR_RE = re.compile(r"<!--\s*((?:\d+:)?\d{2}:\d{2})\s*-->")
_MD_SPEAKER_LABEL_RE = re.compile(
    r"(?m)^(?:\s*<!--\s*(?:\d+:)?\d{2}:\d{2}\s*-->\s*)?\*\*[^*\n:]{1,40}:\*\*\s*"
)
_RAW_PREFIX_RE = re.compile(
    r"^(?:\s*(?:<!--\s*(?:\d+:)?\d{2}:\d{2}\s*-->|\[\s*(?:\d+:)?\d{2}:\d{2}\s*\])\s*)*"
    r"(?:\*\*[^*\n:]{1,40}:\*\*|[A-Za-zÆØÅæøå][A-Za-zÆØÅæøå0-9 _.-]{0,30}:)?\s*"
)

LlmCallFn = Callable[[str, str, float], str]


class TruncatedResponseError(RuntimeError):
    """Raised when the LLM hits max_tokens / num_predict (finish_reason='length')."""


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


def compute_request_hash(
    prompt_hash: str,
    block_content_hash: str,
    prev_context: str,
    llm_cfg: LlmConfig,
) -> str:
    """Fingerprint the exact effective LLM request (prompt + block + prev_context + settings)."""
    payload = json.dumps(
        {
            "prompt_hash": prompt_hash,
            "block_content_hash": block_content_hash,
            "prev_context": prev_context.strip(),
            "model": llm_cfg.model,
            "temperature": llm_cfg.temperature,
            "top_p": llm_cfg.top_p,
            "num_ctx": llm_cfg.num_ctx,
            "max_tokens": llm_cfg.max_tokens,
            "disable_thinking": llm_cfg.disable_thinking,
            "is_ollama": llm_cfg.is_ollama,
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


def count_spoken_words(polished_md: str) -> int:
    """Count spoken words excluding HTML timestamp comments and Markdown speaker labels."""
    no_labels = _MD_SPEAKER_LABEL_RE.sub("", polished_md)
    return count_words(no_labels)


def _strip_prefixes_for_bleed(text: str) -> str:
    """Strip timestamp comments, [MM:SS] markers, and speaker labels before sentence compare."""
    lines = [_RAW_PREFIX_RE.sub("", ln).strip() for ln in text.splitlines() if ln.strip()]
    return " ".join(lines).strip()


def _extract_last_sentence(text: str) -> str:
    cleaned = _strip_prefixes_for_bleed(text)
    if not cleaned:
        return ""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    return parts[-1] if parts else cleaned


def _extract_first_sentence(text: str) -> str:
    cleaned = _strip_prefixes_for_bleed(text)
    if not cleaned:
        return ""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", cleaned) if p.strip()]
    return parts[0] if parts else cleaned


def _detect_context_bleed(prev_context: str, polished_md: str) -> bool:
    if not prev_context.strip() or not polished_md.strip():
        return False
    prev_toks = tokenize_normalized(_extract_last_sentence(prev_context))
    first_toks = tokenize_normalized(_extract_first_sentence(polished_md))
    if len(prev_toks) < 6 or len(first_toks) < 6:
        return False
    prefix = prev_toks[:8]
    return first_toks[: len(prefix)] == prefix


def _check_anchors(block: Block, polished_md: str) -> tuple[bool, list[str]]:
    """Require one anchor per paragraph and validate every anchor falls within block bounds."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", polished_md.strip()) if p.strip()]
    all_have_anchor = bool(paragraphs) and all(bool(_ANCHOR_RE.search(p)) for p in paragraphs)

    min_sec = max(0, block.start_ms // 1000)
    max_sec = (block.end_ms // 1000) + 1
    invalid: list[str] = []
    for match in _ANCHOR_RE.finditer(polished_md):
        ts = match.group(1)
        sec = parse_timestamp_to_seconds(ts)
        if not (min_sec <= sec <= max_sec):
            invalid.append(ts)
    return all_have_anchor, invalid


def _collect_block_asr_provenance(block: Block) -> tuple[list[str], list[str]]:
    prim: set[str] = set()
    sec: set[str] = set()
    for u in block.utterances:
        if u.model:
            entry = f"{u.model}@{u.model_revision}" if u.model_revision else u.model
            prim.add(entry)
        if u.secondary_model:
            label = (
                f"{u.secondary_model} ({u.secondary_backend})"
                if u.secondary_backend
                else u.secondary_model
            )
            sec.add(label)
    return sorted(prim), sorted(sec)


def evaluate_qa(
    block: Block,
    polished_md: str,
    prev_context: str,
    prompt_hash: str,
    model_id: str,
    qa_cfg: QaConfig,
    thinking_leaked: bool = False,
    request_hash: str = "",
    draft_sha256: str = "",
) -> QAReport:
    """Run automated anti-omission, anti-hallucination, anchor, and bleed QA checks."""
    raw_text = " ".join(u.text for u in block.utterances)
    raw_words = count_words(raw_text)
    polished_words = count_spoken_words(polished_md)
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

    has_anchors, invalid_anchors = _check_anchors(block, polished_md)
    if not has_anchors:
        flags.append("missing_anchors")
    if invalid_anchors:
        flags.append("invalid_anchor_timestamp")

    context_bleed = False
    if qa_cfg.check_context_bleed and _detect_context_bleed(prev_context, polished_md):
        context_bleed = True
        flags.append("context_bleed")

    if thinking_leaked:
        flags.append("thinking_leaked")

    uncertainty_count = polished_md.count("[?]")
    prim_models, sec_models = _collect_block_asr_provenance(block)

    return QAReport(
        block_id=block.block_id,
        block_content_hash=block.content_hash,
        prompt_hash=prompt_hash,
        request_hash=request_hash,
        draft_sha256=draft_sha256,
        model=model_id,
        asr_primary_models=prim_models,
        asr_secondary_models=sec_models,
        raw_words=raw_words,
        polished_words=polished_words,
        word_ratio=word_ratio,
        missing_years=missing_years,
        invalid_anchors=invalid_anchors,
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
    """Call a loopback-only OpenAI-compatible /v1/chat/completions endpoint."""
    base = validate_loopback_url(cfg.base_url).rstrip("/")
    url = f"{base}/chat/completions"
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
        payload["chat_template_kwargs"] = {"enable_thinking": False}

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
            with local_urlopen(req, timeout=cfg.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in LLM response: {data}")
            choice = choices[0]
            if choice.get("finish_reason") == "length":
                raise TruncatedResponseError(
                    f"LLM response truncated (finish_reason='length', max_tokens={cfg.max_tokens}). "
                    "Increase llm.max_tokens or reduce blocks.hard_max_words."
                )
            message = choice.get("message") or {}
            content = message.get("content")
            if content is None:
                raise RuntimeError(f"Missing message.content in LLM response: {data}")
            return str(content)
        except TruncatedResponseError:
            raise
        except urllib.error.HTTPError as exc:
            last_err = exc
            if 400 <= exc.code < 500 and exc.code != 429:
                raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc

        if attempt < cfg.max_retries:
            time.sleep(min(2**attempt, 10))

    raise RuntimeError(f"LLM request to {url} failed after {cfg.max_retries} attempts: {last_err}")


def call_ollama_chat(
    cfg: LlmConfig,
    system_msg: str,
    user_msg: str,
    frequency_penalty: float = 0.0,
) -> str:
    """Call local Ollama's native /api/chat endpoint so num_ctx and think=false take effect."""
    base = validate_loopback_url(cfg.ollama_base_url).rstrip("/")
    url = f"{base}/api/chat"
    options: dict[str, Any] = {
        "num_ctx": cfg.num_ctx,
        "temperature": cfg.temperature,
        "top_p": cfg.top_p,
        "num_predict": cfg.max_tokens,
    }
    if frequency_penalty > 0.0:
        options["repeat_penalty"] = 1.0 + frequency_penalty

    payload: dict[str, Any] = {
        "model": cfg.model,
        "stream": False,
        "options": options,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    }
    if cfg.disable_thinking:
        payload["think"] = False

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
            with local_urlopen(req, timeout=cfg.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if data.get("done_reason") == "length":
                raise TruncatedResponseError(
                    f"Ollama response truncated (done_reason='length', max_tokens={cfg.max_tokens}). "
                    "Increase llm.max_tokens or reduce blocks.hard_max_words."
                )
            content = (data.get("message") or {}).get("content")
            if content is None:
                raise RuntimeError(f"Missing message.content in Ollama response: {data}")
            return str(content)
        except TruncatedResponseError:
            raise
        except urllib.error.HTTPError as exc:
            last_err = exc
            if 400 <= exc.code < 500 and exc.code != 429:
                raise
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc

        if attempt < cfg.max_retries:
            time.sleep(min(2**attempt, 10))

    raise RuntimeError(f"Ollama request to {url} failed after {cfg.max_retries} attempts: {last_err}")


def is_final_protected(
    workspace: Path,
    manifest: Manifest,
    block_id: str,
    block_content_hash: str,
) -> bool:
    """Return True if review/<block_id>_final.md is approved or edited by a human.

    An untouched copy seeded by review-pack (matching manifest.review_seeds[block_id]['seed_sha256'])
    is NOT protected and can safely be refreshed when --repolish-stale regenerates its draft.
    """
    approved_hash = manifest.approved_blocks.get(block_id)
    if approved_hash is not None and (not block_content_hash or approved_hash == block_content_hash):
        return True

    final_path = workspace / "review" / f"{block_id}_final.md"
    if not final_path.exists():
        return False

    seed_info = manifest.review_seeds.get(block_id)
    if not seed_info or not seed_info.get("seed_sha256"):
        # Unknown provenance -> conservatively treat as human-edited
        return True

    current_sha = sha256_text(final_path.read_text(encoding="utf-8"))
    return current_sha != seed_info["seed_sha256"]


def _extract_prev_polished_tail(prev_md: str, max_sentences: int = 3) -> str:
    clean = _strip_prefixes_for_bleed(prev_md)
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
    """Polish blocks locally, track effective request/draft hashes, and refresh untouched seeds."""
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

    if llm_call_fn is not None:
        call_fn = llm_call_fn
    elif cfg.llm.is_ollama:
        call_fn = lambda sys_m, usr_m, freq_pen: call_ollama_chat(  # noqa: E731
            cfg.llm, sys_m, usr_m, frequency_penalty=freq_pen
        )
    else:
        call_fn = lambda sys_m, usr_m, freq_pen: call_openai_chat(  # noqa: E731
            cfg.llm, sys_m, usr_m, frequency_penalty=freq_pen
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

        prev_ctx = (
            _extract_prev_polished_tail(prev_polished_md)
            if prev_polished_md
            else block.prev_context_raw
        )
        expected_req_hash = compute_request_hash(
            prompt_hash=prompt_hash,
            block_content_hash=block.content_hash,
            prev_context=prev_ctx,
            llm_cfg=cfg.llm,
        )

        existing_qa: QAReport | None = None
        existing_md_text = ""
        draft_ok = False
        if out_md.exists() and out_md.stat().st_size > 0 and out_qa.exists():
            try:
                existing_md_text = out_md.read_text(encoding="utf-8")
                existing_qa = QAReport.model_validate_json(out_qa.read_text(encoding="utf-8"))
                draft_sha_matches = (
                    not existing_qa.draft_sha256
                    or existing_qa.draft_sha256 == sha256_text(existing_md_text)
                )
                block_hash_matches = (
                    not block.content_hash
                    or not existing_qa.block_content_hash
                    or existing_qa.block_content_hash == block.content_hash
                )
                draft_ok = draft_sha_matches and block_hash_matches
            except ValueError:
                existing_qa = None
                draft_ok = False

        manifest = load_manifest(workspace)
        is_explicit = target_block == block.block_id
        if not is_explicit and draft_ok and existing_qa is not None:
            if not repolish_stale:
                reports.append(existing_qa)
                prev_polished_md = existing_md_text
                continue
            if is_final_protected(workspace, manifest, block.block_id, block.content_hash):
                reports.append(existing_qa)
                prev_polished_md = existing_md_text
                continue
            if existing_qa.request_hash == expected_req_hash:
                reports.append(existing_qa)
                prev_polished_md = existing_md_text
                continue

        user_msg = render_user_prompt(
            block,
            prev_context=prev_ctx,
            disagreement_threshold=cfg.asr.secondary.disagreement_threshold,
        )

        raw_out = call_fn(system_msg, user_msg, 0.0)
        cleaned_md, leaked = strip_thinking_tags(raw_out)
        final_md_text = cleaned_md.strip() + "\n"
        draft_sha = sha256_text(final_md_text)
        report = evaluate_qa(
            block=block,
            polished_md=cleaned_md,
            prev_context=prev_ctx,
            prompt_hash=prompt_hash,
            model_id=cfg.llm.model,
            qa_cfg=cfg.qa,
            thinking_leaked=leaked,
            request_hash=expected_req_hash,
            draft_sha256=draft_sha,
        )

        if report.repetition_warning:
            retry_out = call_fn(system_msg, user_msg, 0.2)
            retry_cleaned, retry_leaked = strip_thinking_tags(retry_out)
            retry_md_text = retry_cleaned.strip() + "\n"
            retry_report = evaluate_qa(
                block=block,
                polished_md=retry_cleaned,
                prev_context=prev_ctx,
                prompt_hash=prompt_hash,
                model_id=cfg.llm.model,
                qa_cfg=cfg.qa,
                thinking_leaked=leaked or retry_leaked,
                request_hash=expected_req_hash,
                draft_sha256=sha256_text(retry_md_text),
            )
            if not retry_report.repetition_warning:
                cleaned_md = retry_cleaned
                final_md_text = retry_md_text
                draft_sha = retry_report.draft_sha256
                report = retry_report

        atomic_write_text(out_md, final_md_text)
        atomic_write_json(out_qa, report.model_dump())

        # Refresh untouched seeded _final.md copy if present and NOT protected
        if reviewed_md.exists() and not is_final_protected(
            workspace, manifest, block.block_id, block.content_hash
        ):
            atomic_write_text(reviewed_md, final_md_text)

            def _update_seed(m: Manifest, bid: str = block.block_id, sha: str = draft_sha, bhash: str = block.content_hash) -> None:
                m.review_seeds[bid] = {"seed_sha256": sha, "block_content_hash": bhash}

            update_manifest(workspace, _update_seed)

        reports.append(report)
        prev_polished_md = cleaned_md

    def _record(m: Manifest) -> None:
        m.stages["polish"] = {
            "model": cfg.llm.model,
            "prompt_hash": prompt_hash,
            "blocks_processed": len(reports),
            "qa_flagged": sum(1 for r in reports if not r.passed),
        }

    update_manifest(workspace, _record)
    return reports
