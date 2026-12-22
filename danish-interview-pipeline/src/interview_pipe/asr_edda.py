"""Primary Danish ASR stage using pinned danish-foundation-models/edda-v0.2-duo."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .audio import SAMPLE_RATE
from .config import load_manifest, update_manifest
from .diarize import compute_diarization_settings_fingerprint
from .models import PipelineConfig, Utterance, is_local_model_path
from .preflight import ensure_asr_gpu_ready
from .utils import (
    append_jsonl,
    detect_repetition_loop,
    read_jsonl_resumable,
    sha256_file,
    sha256_text,
    write_jsonl_atomic,
)

TranscriberFn = Callable[[np.ndarray, str | None], str]


def resolve_utterance_wav(workspace: Path, utt: Utterance) -> Path:
    """Return the per-channel WAV for stereo utterances or the mono master WAV otherwise."""
    if utt.audio_channel is not None:
        return workspace / "audio" / f"master_ch{utt.audio_channel}_16k.wav"
    return workspace / "audio" / "master_16k.wav"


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


def _compute_asr_fingerprint(
    curr: Utterance,
    wav_sha256: str,
    cfg: PipelineConfig,
    prev_prompt: str | None,
) -> str:
    payload = {
        "wav_sha256": wav_sha256,
        "audio_channel": curr.audio_channel,
        "start_ms": curr.start_ms,
        "end_ms": curr.end_ms,
        "forced_split": curr.forced_split,
        "speaker": curr.speaker,
        "model": cfg.asr.primary.model,
        "revision": cfg.asr.primary.revision if not is_local_model_path(cfg.asr.primary.model) else "local",
        "dtype": cfg.asr.primary.dtype,
        "language": cfg.project.language,
        "use_prev_prompt": cfg.asr.primary.use_prev_prompt,
        "max_prompt_gap_ms": cfg.asr.primary.max_prompt_gap_ms,
        "repetition_trim_ms": cfg.asr.primary.repetition_trim_ms,
        "prev_prompt": prev_prompt or "",
    }
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _select_input_utterances(workspace: Path, cfg: PipelineConfig) -> list[Utterance]:
    """Select the authoritative utterance list validated against preprocess & diarization state."""
    manifest = load_manifest(workspace)
    preprocess_fp = manifest.stages.get("preprocess", {}).get("fingerprint", "")

    if cfg.diarization.enabled and not cfg.audio.stereo_speaker_split:
        diar_path = workspace / "work" / "diarized_utterances.jsonl"
        diar_meta = manifest.stages.get("diarize", {})
        if not diar_path.exists():
            raise RuntimeError(
                f"Diarization is enabled but {diar_path} is missing. "
                "Run `interview-pipe diarize` (or set diarization.enabled: false in config.yaml)."
            )
        if diar_meta.get("enabled") is not True:
            raise RuntimeError(
                "Diarization is enabled in config.yaml, but the existing diarization artifact "
                "was created with diarization disabled. Re-run `interview-pipe diarize`."
            )
        diar_fp = diar_meta.get("preprocess_fingerprint", "")
        if preprocess_fp and diar_fp != preprocess_fp:
            raise RuntimeError(
                "Diarization output is stale relative to the latest preprocessing run. "
                "Re-run `interview-pipe diarize` (or set diarization.enabled: false in config.yaml)."
            )
        expected_settings_fp = compute_diarization_settings_fingerprint(cfg)
        recorded_settings_fp = diar_meta.get("settings_fingerprint", "")
        if recorded_settings_fp != expected_settings_fp:
            raise RuntimeError(
                "Diarization output does not match current diarization settings (e.g., speaker_map). "
                "Re-run `interview-pipe diarize`."
            )
        return [Utterance.model_validate(r) for r in read_jsonl_resumable(diar_path)[0]]

    vad_path = workspace / "work" / "vad_utterances.jsonl"
    if not vad_path.exists():
        raise FileNotFoundError(
            f"Missing {vad_path}. Run `interview-pipe preprocess` first."
        )
    raw_utts = [Utterance.model_validate(r) for r in read_jsonl_resumable(vad_path)[0]]
    return [
        u.model_copy(update={"speaker": u.speaker or cfg.audio.default_speaker})
        for u in raw_utts
    ]


def _slice_audio(
    wav_path: Path,
    start_ms: int,
    end_ms: int,
    trim_ms: int = 0,
) -> np.ndarray:
    """Read an exact [start_ms, end_ms] slice directly from a 16 kHz mono WAV."""
    eff_start_ms = start_ms + trim_ms
    eff_end_ms = end_ms - trim_ms
    if eff_end_ms <= eff_start_ms:
        eff_start_ms, eff_end_ms = start_ms, end_ms

    start_frame = max(0, int(round(eff_start_ms * SAMPLE_RATE / 1000)))
    end_frame = max(start_frame + 1, int(round(eff_end_ms * SAMPLE_RATE / 1000)))
    frames = end_frame - start_frame
    audio, sr = sf.read(
        wav_path,
        start=start_frame,
        frames=frames,
        dtype="float32",
        always_2d=False,
    )
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV, got {sr} Hz: {wav_path}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32)


def _load_edda_transcriber(cfg: PipelineConfig) -> tuple[TranscriberFn, Callable[[], None]]:
    """Load edda-v0.2-duo from a pinned revision or expanded local snapshot path."""
    try:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "Transformers / PyTorch not installed. Install ASR extras: pip install -e \".[asr]\""
        ) from exc

    repo = cfg.asr.primary.model
    is_local = is_local_model_path(repo)
    load_kwargs: dict[str, Any] = {"local_files_only": cfg.asr.primary.local_files_only}
    if is_local:
        repo = str(Path(repo).expanduser().resolve())
    else:
        load_kwargs["revision"] = cfg.asr.primary.revision

    dtype = getattr(torch, cfg.asr.primary.dtype, torch.float16)
    device = cfg.asr.primary.device

    processor = AutoProcessor.from_pretrained(repo, **load_kwargs)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        repo,
        trust_remote_code=True,
        torch_dtype=dtype,
        **load_kwargs,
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
    """Transcribe utterances with fingerprint-validated resumption and per-channel slicing."""
    utterances = _select_input_utterances(workspace, cfg)
    out_path = workspace / "asr" / "edda_utterances.jsonl"

    raw_existing, recovered_torn_tail = read_jsonl_resumable(out_path)
    existing_map: dict[str, Utterance] = {
        u.utt_id: u for u in (Utterance.model_validate(r) for r in raw_existing)
    }

    wav_hash_cache: dict[Path, str] = {}

    def _wav_info(utt: Utterance) -> tuple[Path, str]:
        p = resolve_utterance_wav(workspace, utt)
        if not p.exists():
            raise FileNotFoundError(f"Missing audio file for {utt.utt_id}: {p}")
        if p not in wav_hash_cache:
            wav_hash_cache[p] = sha256_file(p)
        return p, wav_hash_cache[p]

    valid_prefix: list[Utterance] = []
    valid_ids: set[str] = set()
    prev_valid: Utterance | None = None
    needs_rewrite = recovered_torn_tail

    for curr in utterances:
        _, wav_sha = _wav_info(curr)
        prompt = (
            prev_valid.text
            if (
                cfg.asr.primary.use_prev_prompt
                and should_use_prev_prompt(prev_valid, curr, cfg.asr.primary.max_prompt_gap_ms)
            )
            else None
        )
        expected_fp = _compute_asr_fingerprint(curr, wav_sha, cfg, prompt)
        cached = existing_map.get(curr.utt_id)
        if cached and cached.text.strip() and cached.asr_fingerprint == expected_fp:
            valid_prefix.append(cached)
            valid_ids.add(curr.utt_id)
            prev_valid = cached
        else:
            if existing_map:
                needs_rewrite = True
            break

    if needs_rewrite or (len(existing_map) != len(valid_ids)):
        write_jsonl_atomic(out_path, [u.model_dump() for u in valid_prefix])

    pending_utts = utterances[len(valid_prefix) :]
    cleanup_fn: Callable[[], None] | None = None
    active_fn = transcriber_fn

    if pending_utts and active_fn is None:
        ensure_asr_gpu_ready(cfg)
        active_fn, cleanup_fn = _load_edda_transcriber(cfg)

    model_rev = (
        "local"
        if is_local_model_path(cfg.asr.primary.model)
        else cfg.asr.primary.revision
    )
    results: list[Utterance] = list(valid_prefix)
    prev_utt: Utterance | None = valid_prefix[-1] if valid_prefix else None

    try:
        for curr in pending_utts:
            assert active_fn is not None
            wav_path, wav_sha = _wav_info(curr)
            audio_slice = _slice_audio(wav_path, curr.start_ms, curr.end_ms)
            prompt = (
                prev_utt.text
                if (
                    cfg.asr.primary.use_prev_prompt
                    and should_use_prev_prompt(prev_utt, curr, cfg.asr.primary.max_prompt_gap_ms)
                )
                else None
            )
            fp = _compute_asr_fingerprint(curr, wav_sha, cfg, prompt)

            text = active_fn(audio_slice, prompt).strip()
            warnings = list(curr.warnings)

            if not text:
                # Retry once without prompt before rejecting empty speech utterance
                text = active_fn(audio_slice, None).strip()
                if not text:
                    raise RuntimeError(
                        f"Empty ASR transcription returned for {curr.utt_id} "
                        f"[{curr.start_ms}..{curr.end_ms} ms]; refusing to cache empty speech."
                    )

            if detect_repetition_loop(text):
                # Preserve full audio slice when retrying forced_split utterances
                retry_trim = 0 if curr.forced_split else cfg.asr.primary.repetition_trim_ms
                retry_slice = _slice_audio(
                    wav_path,
                    curr.start_ms,
                    curr.end_ms,
                    trim_ms=retry_trim,
                )
                retry_text = active_fn(retry_slice, None).strip()
                if not retry_text:
                    raise RuntimeError(
                        f"Empty ASR transcription returned on repetition retry for {curr.utt_id} "
                        f"[{curr.start_ms}..{curr.end_ms} ms]; refusing to cache empty speech."
                    )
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
                    "model_revision": model_rev,
                    "asr_fingerprint": fp,
                    "warnings": warnings,
                }
            )
            append_jsonl(out_path, completed.model_dump())
            results.append(completed)
            prev_utt = completed
    finally:
        if cleanup_fn is not None:
            cleanup_fn()

    edda_sha = sha256_file(out_path) if out_path.exists() else ""

    def _record(m: Any) -> None:
        m.stages["asr_edda"] = {
            "model": cfg.asr.primary.model,
            "revision": model_rev,
            "edda_sha256": edda_sha,
            "utterance_count": len(results),
            "warnings": sum(1 for u in results if "repetition_detected" in u.warnings),
            "recovered_torn_tail": recovered_torn_tail,
        }

    update_manifest(workspace, _record)
    return results
