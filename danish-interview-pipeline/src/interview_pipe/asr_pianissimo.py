"""Optional secondary Danish ASR (KlangAI/pianissimo-da) and disagreement merging."""

from __future__ import annotations

import difflib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import soundfile as sf
import yaml

from .asr_edda import _slice_audio, resolve_utterance_wav
from .audio import SAMPLE_RATE
from .config import update_manifest
from .models import GlossaryFile, PipelineConfig, Utterance
from .preflight import ensure_gpu_ready
from .utils import read_jsonl_resumable, sha256_file, tokenize_normalized, write_jsonl_atomic


def compute_agreement_score(text_a: str, text_b: str) -> float:
    """Normalized token-level similarity in [0.0, 1.0] (case/punctuation-insensitive)."""
    toks_a = tokenize_normalized(text_a)
    toks_b = tokenize_normalized(text_b)
    if not toks_a and not toks_b:
        return 1.0
    if not toks_a or not toks_b:
        return 0.0
    return round(difflib.SequenceMatcher(a=toks_a, b=toks_b).ratio(), 4)


def merge_asr_outputs(
    primary: list[Utterance],
    secondary_map: dict[str, str],
    secondary_model: str | None = None,
    secondary_backend: str | None = None,
) -> list[Utterance]:
    """Attach optional secondary ASR hypotheses, disagreement scores, and actual provenance."""
    merged: list[Utterance] = []
    for u in primary:
        sec_text = secondary_map.get(u.utt_id)
        if sec_text is None:
            merged.append(
                u.model_copy(
                    update={
                        "secondary_text": None,
                        "secondary_model": None,
                        "secondary_backend": None,
                        "agreement_score": None,
                    }
                )
            )
        else:
            score = compute_agreement_score(u.text, sec_text)
            merged.append(
                u.model_copy(
                    update={
                        "secondary_text": sec_text.strip(),
                        "secondary_model": secondary_model,
                        "secondary_backend": secondary_backend,
                        "agreement_score": score,
                    }
                )
            )
    return merged


def _run_pianissimo_gguf(
    workspace: Path,
    utterances: list[Utterance],
    cfg: PipelineConfig,
) -> tuple[dict[str, str], str]:
    cli = cfg.asr.secondary.transcribe_cli
    if not shutil.which(cli):
        raise RuntimeError(
            f"Secondary ASR backend 'gguf' requires '{cli}' (from transcribe.cpp) on PATH."
        )
    raw_gguf = cfg.asr.secondary.gguf_path.strip() or cfg.asr.secondary.model.strip()
    gguf_path = Path(raw_gguf).expanduser() if raw_gguf else Path("")
    if not raw_gguf or not gguf_path.exists():
        raise FileNotFoundError(
            f"Set asr.secondary.gguf_path (or asr.secondary.model) to a local pianissimo-da GGUF file (got {raw_gguf!r})."
        )

    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="pianissimo_") as tmp_dir:
        for u in utterances:
            slice_wav = Path(tmp_dir) / f"{u.utt_id}.wav"
            wav_path = resolve_utterance_wav(workspace, u)
            audio = _slice_audio(wav_path, u.start_ms, u.end_ms)
            sf.write(slice_wav, audio, SAMPLE_RATE, subtype="PCM_16")
            proc = subprocess.run(
                [cli, "-m", str(gguf_path), "-l", cfg.project.language, str(slice_wav)],
                capture_output=True,
                text=True,
                check=True,
            )
            out[u.utt_id] = proc.stdout.strip()
    return out, gguf_path.name


def _run_pianissimo_onnx(
    workspace: Path,
    utterances: list[Utterance],
    cfg: PipelineConfig,
) -> tuple[dict[str, str], str]:
    try:
        import onnx_asr
    except ImportError as exc:
        raise RuntimeError(
            "Secondary ASR backend 'onnx' requires onnx-asr: pip install -e \".[onnx]\""
        ) from exc

    model_id = cfg.asr.secondary.model.strip() or "KlangAI/pianissimo-da-onnx"
    model = onnx_asr.load_model(model_id, quantization="int8")
    out: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="pianissimo_onnx_") as tmp_dir:
        for u in utterances:
            slice_wav = Path(tmp_dir) / f"{u.utt_id}.wav"
            wav_path = resolve_utterance_wav(workspace, u)
            audio = _slice_audio(wav_path, u.start_ms, u.end_ms)
            sf.write(slice_wav, audio, SAMPLE_RATE, subtype="PCM_16")
            out[u.utt_id] = str(model.recognize(str(slice_wav))).strip()
    return out, f"{model_id}:int8"


def _load_glossary_phrases(workspace: Path) -> list[str]:
    path = workspace / "prompts" / "glossary.yaml"
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    glossary = GlossaryFile.model_validate(raw)
    return [e.canonical for e in glossary.entries if e.canonical.strip()]


def _run_pianissimo_nemo(
    workspace: Path,
    utterances: list[Utterance],
    cfg: PipelineConfig,
) -> tuple[dict[str, str], str]:
    try:
        import copy

        import torch
        from nemo.collections.asr.models import ASRModel
        from omegaconf import open_dict
    except ImportError as exc:
        raise RuntimeError(
            "Secondary ASR backend 'nemo' requires nemo_toolkit[asr] (recommended in a separate venv)."
        ) from exc

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        ensure_gpu_ready(cfg, device="cuda", min_free_vram_mib=3000)

    model_id = cfg.asr.secondary.model.strip() or "KlangAI/pianissimo-da"
    device = torch.device("cuda" if use_cuda else "cpu")
    model = ASRModel.from_pretrained(model_id, map_location=device).eval()

    phrases = _load_glossary_phrases(workspace)
    if phrases:
        decoding = copy.deepcopy(model.cfg.decoding)
        with open_dict(decoding):
            decoding.strategy = "greedy_batch"
            decoding.greedy.boosting_tree = {
                "key_phrases_list": phrases,
                "context_score": 1.0,
                "depth_scaling": 2.0,
                "use_triton": False,
            }
            decoding.greedy.boosting_tree_alpha = 1.0
        model.change_decoding_strategy(decoding)

    out: dict[str, str] = {}
    try:
        with tempfile.TemporaryDirectory(prefix="pianissimo_nemo_") as tmp_dir:
            wav_paths: list[str] = []
            for u in utterances:
                slice_wav = Path(tmp_dir) / f"{u.utt_id}.wav"
                wav_path = resolve_utterance_wav(workspace, u)
                audio = _slice_audio(wav_path, u.start_ms, u.end_ms)
                sf.write(slice_wav, audio, SAMPLE_RATE, subtype="PCM_16")
                wav_paths.append(str(slice_wav))
            with torch.inference_mode():
                hyps = model.transcribe(audio=wav_paths, batch_size=4, return_hypotheses=True)
            for u, hyp in zip(utterances, hyps, strict=True):
                out[u.utt_id] = str(hyp.text).strip()
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out, model_id


def run_secondary_asr_and_merge(
    workspace: Path,
    cfg: PipelineConfig,
    enable_dual: bool = False,
) -> list[Utterance]:
    """Run optional KlangAI/pianissimo-da on per-channel audio and write asr/merged_utterances.jsonl."""
    edda_path = workspace / "asr" / "edda_utterances.jsonl"
    if not edda_path.exists():
        raise FileNotFoundError(f"Missing {edda_path}. Run Edda ASR first.")

    edda_sha = sha256_file(edda_path)
    primary = [Utterance.model_validate(r) for r in read_jsonl_resumable(edda_path)[0]]
    secondary_map: dict[str, str] = {}
    sec_model: str | None = None
    sec_backend: str | None = None

    if enable_dual or cfg.asr.secondary.enabled:
        sec_backend = cfg.asr.secondary.backend
        if sec_backend == "gguf":
            secondary_map, sec_model = _run_pianissimo_gguf(workspace, primary, cfg)
        elif sec_backend == "onnx":
            secondary_map, sec_model = _run_pianissimo_onnx(workspace, primary, cfg)
        elif sec_backend == "nemo":
            secondary_map, sec_model = _run_pianissimo_nemo(workspace, primary, cfg)
        else:
            raise ValueError(f"Unsupported secondary ASR backend: {sec_backend!r}")

        sec_records = [
            {"utt_id": u_id, "text": text, "backend": sec_backend, "model": sec_model}
            for u_id, text in secondary_map.items()
        ]
        write_jsonl_atomic(workspace / "asr" / "pianissimo_utterances.jsonl", sec_records)

    merged = merge_asr_outputs(
        primary,
        secondary_map,
        secondary_model=sec_model,
        secondary_backend=sec_backend,
    )
    merged_path = workspace / "asr" / "merged_utterances.jsonl"
    write_jsonl_atomic(merged_path, [u.model_dump() for u in merged])

    threshold = cfg.asr.secondary.disagreement_threshold
    disagreements = sum(
        1 for u in merged if u.agreement_score is not None and u.agreement_score < threshold
    )

    def _record(m: Any) -> None:
        m.stages["asr_merged"] = {
            "dual_enabled": bool(secondary_map),
            "backend": sec_backend if secondary_map else None,
            "model": sec_model if secondary_map else None,
            "edda_sha256": edda_sha,
            "utterance_count": len(merged),
            "disagreements": disagreements,
        }

    update_manifest(workspace, _record)
    return merged
