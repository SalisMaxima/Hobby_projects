"""Primary Danish ASR stage using danish-foundation-models/edda-v0.2-duo."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .audio import SAMPLE_RATE
from .config import load_manifest, save_manifest
from .models import PipelineConfig, Utterance
from .utils import append_jsonl, detect_repetition_loop, read_jsonl

TranscriberFn = Callable[[np.ndarray, str | None], str]


def should_use_prev_prompt(
    prev_utt: Utterance | None,
    curr_utt: Utterance,
    max_gap_ms: int,
) -> bool:
    """Gate Whisper <|startofprev|> conditioning to avoid cross-speaker error cascades."""
    if prev_utt is None:
        return False
    if not prev_utt.text.strip():
        return False
    if prev_utt.speaker != curr_utt.speaker:
        return False
    if curr_utt.gap_before_ms > max_gap_ms:
        return False
    return "repetition_detected" not in prev_utt.warnings


def _slice_audio(
    master_wav: Path,
    start_ms: int,
    end_ms: int,
    trim_ms: int = 0,
) -> np.ndarray:
    """Read an exact [start_ms, end_ms] slice directly from master_16k.wav."""
    eff_start_ms = start_ms + trim_ms
    eff_end_ms = end_ms - trim_ms
    if eff_end_ms <= eff_start_ms:
        eff_start_ms, eff_end_ms = start_ms, end_ms

    start_frame = max(0, int(round(eff_start_ms * SAMPLE_RATE / 1000)))
    end_frame = max(start_frame + 1, int(round(eff_end_ms * SAMPLE_RATE / 1000)))
    frames = end_frame - start_frame
    audio, sr = sf.read(
        master_wav,
        start=start_frame,
        frames=frames,
        dtype="float32",
        always_2d=False,
    )
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz master WAV, got {sr} Hz")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _load_edda_transcriber(cfg: PipelineConfig) -> tuple[TranscriberFn, Callable[[], None]]:
    """Load edda-v0.2-duo directly via AutoModelForSpeechSeq2Seq (no pipeline chunk bug)."""
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Transformers / PyTorch not installed. Install ASR extras: pip install -e \".[asr]\""
        ) from exc

    repo = cfg.asr.primary.model
    dtype = getattr(torch, cfg.asr.primary.dtype, torch.float16)
    device = cfg.asr.primary.device

    processor = AutoProcessor.from_pretrained(repo)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        repo,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    sig = inspect.signature(model.transcribe)
    supports_prompt = "prompt" in sig.parameters
    supports_language = "language" in sig.parameters

    def _transcribe(audio: np.ndarray, prompt: str | None) -> str:
        kwargs: dict[str, Any] = {}
        if supports_language:
            kwargs["language"] = cfg.project.language
        if supports_prompt and prompt:
            kwargs["prompt"] = prompt
        with torch.inference_mode():
            outputs = model.transcribe([audio], processor, **kwargs)
        if isinstance(outputs, list) and outputs:
            item = outputs[0]
            return (item["text"] if isinstance(item, dict) else str(item)).strip()
        if isinstance(outputs, dict):
            return str(outputs.get("text", "")).strip()
        return str(outputs).strip()

    def _cleanup() -> None:
        nonlocal model, processor
        del model
        del processor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return _transcribe, _cleanup


def transcribe_utterances_edda(
    workspace: Path,
    cfg: PipelineConfig,
    transcriber_fn: TranscriberFn | None = None,
) -> list[Utterance]:
    """Transcribe VAD/diarized utterances with edda-v0.2-duo, resuming cleanly from JSONL."""
    utt_path = workspace / "work" / "diarized_utterances.jsonl"
    if not utt_path.exists():
        utt_path = workspace / "work" / "vad_utterances.jsonl"
    if not utt_path.exists():
        raise FileNotFoundError(
            f"No utterance file found in {workspace / 'work'}. Run `interview-pipe preprocess` first."
        )

    master_wav = workspace / "audio" / "master_16k.wav"
    if not master_wav.exists():
        raise FileNotFoundError(f"Missing {master_wav}. Run `interview-pipe preprocess` first.")

    utterances = [Utterance.model_validate(r) for r in read_jsonl(utt_path)]
    out_path = workspace / "asr" / "edda_utterances.jsonl"
    existing_map: dict[str, Utterance] = {
        u.utt_id: u for u in (Utterance.model_validate(r) for r in read_jsonl(out_path))
    }

    pending = [u for u in utterances if u.utt_id not in existing_map]
    cleanup_fn: Callable[[], None] | None = None
    active_fn = transcriber_fn

    if pending and active_fn is None:
        active_fn, cleanup_fn = _load_edda_transcriber(cfg)

    prev_utt: Utterance | None = None
    results: list[Utterance] = []
    try:
        for curr in utterances:
            if curr.utt_id in existing_map:
                done = existing_map[curr.utt_id]
                results.append(done)
                prev_utt = done
                continue

            assert active_fn is not None
            audio_slice = _slice_audio(master_wav, curr.start_ms, curr.end_ms)
            prompt = (
                prev_utt.text
                if (
                    cfg.asr.primary.use_prev_prompt
                    and should_use_prev_prompt(prev_utt, curr, cfg.asr.primary.max_prompt_gap_ms)
                )
                else None
            )

            text = active_fn(audio_slice, prompt).strip()
            warnings = list(curr.warnings)

            if detect_repetition_loop(text):
                trimmed_slice = _slice_audio(
                    master_wav,
                    curr.start_ms,
                    curr.end_ms,
                    trim_ms=cfg.asr.primary.repetition_trim_ms,
                )
                retry_text = active_fn(trimmed_slice, None).strip()
                if detect_repetition_loop(retry_text):
                    warnings.append("repetition_detected")
                    text = retry_text
                else:
                    warnings.append("repetition_retried_clean")
                    text = retry_text

            completed = curr.model_copy(
                update={
                    "text": text,
                    "model": cfg.asr.primary.model,
                    "warnings": warnings,
                }
            )
            append_jsonl(out_path, completed.model_dump())
            existing_map[completed.utt_id] = completed
            results.append(completed)
            prev_utt = completed
    finally:
        if cleanup_fn is not None:
            cleanup_fn()

    manifest = load_manifest(workspace)
    manifest.stages["asr_edda"] = {
        "model": cfg.asr.primary.model,
        "utterance_count": len(results),
        "warnings": sum(1 for u in results if "repetition_detected" in u.warnings),
    }
    save_manifest(workspace, manifest)
    return results
