"""Audio normalization (ffmpeg) and Silero VAD pause-bounded utterance segmentation."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import load_manifest, update_manifest
from .models import AudioConfig, Manifest, PipelineConfig, Utterance, VadConfig
from .preflight import verify_source_audio
from .utils import sha256_file, sha256_text, write_jsonl_atomic

SAMPLE_RATE = 16000


def build_ffmpeg_normalize_cmd(
    source: Path,
    output: Path,
    cfg: AudioConfig,
    pilot_seconds: int | None = None,
    channel_index: int | None = None,
) -> list[str]:
    """Build the ffmpeg command for 16 kHz mono PCM16 normalization."""
    filters: list[str] = []
    if channel_index is not None:
        filters.append(f"pan=mono|c0=c{channel_index}")
    filters.append(f"highpass=f={cfg.highpass_hz}")
    filters.append(
        f"loudnorm=I={cfg.loudnorm_target_i}:TP={cfg.loudnorm_tp}:LRA={cfg.loudnorm_lra}"
    )

    cmd = ["ffmpeg", "-y", "-i", str(source)]
    if pilot_seconds is not None and pilot_seconds > 0:
        cmd.extend(["-t", str(pilot_seconds)])
    cmd.extend(
        [
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-af",
            ",".join(filters),
            "-c:a",
            "pcm_s16le",
            str(output),
        ]
    )
    return cmd


def normalize_audio(
    workspace: Path,
    cfg: PipelineConfig,
    pilot_seconds: int | None = None,
    stage_prefix: str = "",
) -> list[Path]:
    """Verify source SHA-256 first, then normalize source audio to 16 kHz mono WAV(s).

    When stage_prefix is provided, writes staged temporary WAVs instead of overwriting
    live master WAVs directly.
    """
    source, _ = verify_source_audio(workspace, cfg)

    out_dir = workspace / "audio"
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []

    master = out_dir / f"{stage_prefix}master_16k.wav"
    cmd_mix = build_ffmpeg_normalize_cmd(source, master, cfg.audio, pilot_seconds=pilot_seconds)
    subprocess.run(cmd_mix, check=True)
    outputs.append(master)

    if cfg.audio.stereo_speaker_split:
        for ch_idx in (0, 1):
            ch_out = out_dir / f"{stage_prefix}master_ch{ch_idx}_16k.wav"
            cmd_ch = build_ffmpeg_normalize_cmd(
                source,
                ch_out,
                cfg.audio,
                pilot_seconds=pilot_seconds,
                channel_index=ch_idx,
            )
            subprocess.run(cmd_ch, check=True)
            outputs.append(ch_out)

    return outputs


def find_lowest_rms_split_ms(
    samples: np.ndarray,
    sample_rate: int,
    seg_start_ms: int,
    seg_end_ms: int,
    window_start_offset_ms: int = 18_000,
    window_end_offset_ms: int = 27_000,
    frame_ms: int = 200,
) -> int:
    """Locate the lowest-energy RMS frame inside [seg_start + 18s, seg_start + 27s]."""
    search_start_ms = seg_start_ms + window_start_offset_ms
    search_end_ms = min(seg_end_ms - frame_ms, seg_start_ms + window_end_offset_ms)
    if search_end_ms <= search_start_ms:
        return seg_start_ms + (seg_end_ms - seg_start_ms) // 2

    frame_samples = max(1, int(sample_rate * frame_ms / 1000))
    step_samples = max(1, frame_samples // 2)
    start_idx = max(0, int(sample_rate * search_start_ms / 1000))
    end_idx = min(len(samples), int(sample_rate * search_end_ms / 1000))

    if end_idx - start_idx < frame_samples:
        return (search_start_ms + search_end_ms) // 2

    best_rms = float("inf")
    best_sample = start_idx
    for pos in range(start_idx, end_idx - frame_samples + 1, step_samples):
        frame = samples[pos : pos + frame_samples]
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        if rms < best_rms:
            best_rms = rms
            best_sample = pos + frame_samples // 2

    return int(round(best_sample * 1000 / sample_rate))


def merge_and_cap_segments(
    raw_segments: list[tuple[int, int]],
    samples: np.ndarray,
    sample_rate: int,
    vad_cfg: VadConfig,
    speaker: str | None = None,
    audio_channel: int | None = None,
    id_prefix: str = "utt",
) -> list[Utterance]:
    """Merge short adjacent speech segments and hard-cap every utterance <= max_utterance_s."""
    if not raw_segments:
        return []

    max_ms = max(200, int(round(vad_cfg.max_utterance_s * 1000)))
    target_min_ms = int(round(vad_cfg.target_min_utterance_s * 1000))
    merge_gap_ms = vad_cfg.merge_gap_ms

    cleaned = sorted((max(0, s), max(0, e)) for s, e in raw_segments if e > s)
    if not cleaned:
        return []

    merged: list[tuple[int, int]] = [cleaned[0]]
    for start_ms, end_ms in cleaned[1:]:
        prev_s, prev_e = merged[-1]
        gap = start_ms - prev_e
        combined_dur = end_ms - prev_s
        prev_dur = prev_e - prev_s
        if (
            gap <= merge_gap_ms
            and combined_dur <= max_ms
            and (prev_dur < target_min_ms or (end_ms - start_ms) < target_min_ms)
        ):
            merged[-1] = (prev_s, end_ms)
        else:
            merged.append((start_ms, end_ms))

    capped: list[tuple[int, int, bool]] = []
    for seg_s, seg_e in merged:
        cur_s = seg_s
        was_forced = False
        while seg_e - cur_s > max_ms:
            split_ms = find_lowest_rms_split_ms(
                samples=samples,
                sample_rate=sample_rate,
                seg_start_ms=cur_s,
                seg_end_ms=seg_e,
                window_start_offset_ms=min(18_000, int(max_ms * 0.64)),
                window_end_offset_ms=min(27_000, int(max_ms * 0.96)),
            )
            if split_ms <= cur_s or split_ms >= seg_e:
                split_ms = cur_s + max_ms
            capped.append((cur_s, split_ms, True))
            cur_s = split_ms
            was_forced = True
        if seg_e > cur_s:
            capped.append((cur_s, seg_e, was_forced))

    utterances: list[Utterance] = []
    prev_end = 0
    for idx, (s, e, forced) in enumerate(capped, start=1):
        gap_before = s - prev_end if idx > 1 else s
        utterances.append(
            Utterance(
                utt_id=f"{id_prefix}_{idx:05d}",
                start_ms=s,
                end_ms=e,
                duration_ms=e - s,
                gap_before_ms=max(0, gap_before),
                forced_split=forced,
                audio_channel=audio_channel,
                speaker=speaker,
            )
        )
        prev_end = e

    return utterances


def run_silero_vad(
    wav_path: Path,
    vad_cfg: VadConfig,
    speaker: str | None = None,
    audio_channel: int | None = None,
) -> list[Utterance]:
    """Run Silero VAD on CPU against a 16 kHz mono WAV file."""
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:
        raise RuntimeError(
            "Silero VAD dependencies missing. Install ASR extras: pip install -e \".[asr]\""
        ) from exc

    if vad_cfg.cpu_threads > 0:
        torch.set_num_threads(vad_cfg.cpu_threads)

    samples, sr = sf.read(wav_path, dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz WAV, got {sr} Hz: {wav_path}")

    model = load_silero_vad()
    audio_tensor = torch.from_numpy(samples)
    raw_ts = get_speech_timestamps(
        audio_tensor,
        model,
        sampling_rate=SAMPLE_RATE,
        min_speech_duration_ms=vad_cfg.min_speech_duration_ms,
        min_silence_duration_ms=vad_cfg.min_silence_duration_ms,
        speech_pad_ms=vad_cfg.speech_pad_ms,
        return_seconds=False,
    )
    raw_segments = [
        (int(round(t["start"] * 1000 / SAMPLE_RATE)), int(round(t["end"] * 1000 / SAMPLE_RATE)))
        for t in raw_ts
    ]
    return merge_and_cap_segments(
        raw_segments=raw_segments,
        samples=samples,
        sample_rate=SAMPLE_RATE,
        vad_cfg=vad_cfg,
        speaker=speaker,
        audio_channel=audio_channel,
    )


def compute_preprocess_fingerprint(
    wav_hashes: dict[str, str],
    cfg: PipelineConfig,
    pilot_seconds: int | None,
) -> str:
    """Compute a deterministic fingerprint representing the normalized audio and VAD settings."""
    payload = {
        "wav_hashes": wav_hashes,
        "vad": cfg.vad.model_dump(),
        "pilot_seconds": pilot_seconds,
        "stereo_speaker_split": cfg.audio.stereo_speaker_split,
        "left_channel_speaker": cfg.audio.left_channel_speaker,
        "right_channel_speaker": cfg.audio.right_channel_speaker,
    }
    return sha256_text(json.dumps(payload, sort_keys=True))


def run_preprocess(
    workspace: Path,
    cfg: PipelineConfig,
    pilot_seconds: int | None = None,
    force_reprocess: bool = False,
) -> list[Utterance]:
    """Stage normalization + VAD, then atomically publish audio and invalidate downstream stages."""
    manifest = load_manifest(workspace)
    review_dir = workspace / "review"
    has_reviewed = (review_dir.exists() and any(review_dir.glob("block_*_final.md"))) or bool(
        manifest.approved_blocks
    )
    if has_reviewed and not force_reprocess:
        raise RuntimeError(
            "Workspace already contains reviewed or approved transcript files. "
            "Use a separate workspace (recommended for full runs after a pilot), or pass "
            "--force-reprocess to replace audio and invalidate dependent stages "
            "(human-edited review/*_final.md files will not be deleted)."
        )

    stage_prefix = f".staging.{os.getpid()}."
    staged_paths: list[Path] = []
    try:
        staged_paths = normalize_audio(
            workspace, cfg, pilot_seconds=pilot_seconds, stage_prefix=stage_prefix
        )

        # Compute hashes keyed by the final published filenames
        wav_hashes: dict[str, str] = {}
        staged_map: list[tuple[Path, Path]] = []
        for sp in staged_paths:
            final_name = sp.name.removeprefix(stage_prefix)
            wav_hashes[final_name] = sha256_file(sp)
            staged_map.append((sp, workspace / "audio" / final_name))

        if cfg.audio.stereo_speaker_split:
            left_utts = run_silero_vad(
                workspace / "audio" / f"{stage_prefix}master_ch0_16k.wav",
                cfg.vad,
                speaker=cfg.audio.left_channel_speaker,
                audio_channel=0,
            )
            right_utts = run_silero_vad(
                workspace / "audio" / f"{stage_prefix}master_ch1_16k.wav",
                cfg.vad,
                speaker=cfg.audio.right_channel_speaker,
                audio_channel=1,
            )
            combined = sorted(
                left_utts + right_utts,
                key=lambda u: (u.start_ms, u.end_ms, u.audio_channel or 0),
            )
            utterances: list[Utterance] = []
            prev_end = 0
            for idx, u in enumerate(combined, start=1):
                gap = u.start_ms - prev_end if idx > 1 else u.start_ms
                utterances.append(
                    u.model_copy(
                        update={"utt_id": f"utt_{idx:05d}", "gap_before_ms": max(0, gap)}
                    )
                )
                prev_end = max(prev_end, u.end_ms)
        else:
            utterances = run_silero_vad(
                workspace / "audio" / f"{stage_prefix}master_16k.wav",
                cfg.vad,
            )
    except Exception:
        for sp in staged_paths:
            with contextlib.suppress(OSError):
                sp.unlink()
        raise

    fingerprint = compute_preprocess_fingerprint(wav_hashes, cfg, pilot_seconds)
    out_path = workspace / "work" / "vad_utterances.jsonl"

    # Invalidate dependent stages BEFORE publishing the new master WAVs
    def _invalidate_and_record(m: Manifest) -> None:
        for dep in ("diarize", "asr_edda", "asr_merged", "blocks", "polish"):
            m.stages.pop(dep, None)
        m.approved_blocks.clear()
        m.stages["preprocess"] = {
            "fingerprint": fingerprint,
            "wav_hashes": wav_hashes,
            "utterance_count": len(utterances),
            "pilot_seconds": pilot_seconds,
            "stereo_speaker_split": cfg.audio.stereo_speaker_split,
        }

    # Commit invalidation of dependent stages BEFORE publishing new master WAVs
    update_manifest(workspace, _invalidate_and_record)
    for sp, dest in staged_map:
        os.replace(sp, dest)
    write_jsonl_atomic(out_path, [u.model_dump() for u in utterances])
    return utterances
