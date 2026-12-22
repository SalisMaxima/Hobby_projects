"""Optional speaker diarization (pyannote/speaker-diarization-3.1) and contiguous alignment."""

from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import load_manifest, update_manifest
from .models import PipelineConfig, Utterance
from .preflight import ensure_gpu_ready
from .utils import format_timestamp_mmss, read_jsonl, sha256_text, write_jsonl_atomic


def compute_diarization_settings_fingerprint(cfg: PipelineConfig) -> str:
    """Hash effective diarization configuration so speaker_map/enabled changes invalidate labels."""
    payload = {
        "enabled": cfg.diarization.enabled,
        "model": cfg.diarization.model,
        "num_speakers": cfg.diarization.num_speakers,
        "min_overlap_ratio": cfg.diarization.min_overlap_ratio,
        "speaker_map": cfg.diarization.speaker_map,
        "default_speaker": cfg.audio.default_speaker,
    }
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def _overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _build_contiguous_subsegments(
    utt_start: int,
    utt_end: int,
    overlapping: list[tuple[int, int, str]],
    min_piece_ms: int = 250,
) -> list[tuple[int, int, str]]:
    """Partition [utt_start, utt_end] contiguously using diarization turns with zero dropped audio."""
    if not overlapping:
        return []

    clipped = sorted(overlapping, key=lambda x: (x[0], -(x[1] - x[0])))
    resolved: list[tuple[int, int, str]] = []
    for s_ms, e_ms, spk in clipped:
        s_clamped = max(utt_start, s_ms)
        e_clamped = min(utt_end, e_ms)
        if e_clamped <= s_clamped:
            continue
        if resolved and s_clamped < resolved[-1][1]:
            s_clamped = resolved[-1][1]
            if e_clamped <= s_clamped:
                continue
        resolved.append((s_clamped, e_clamped, spk))

    if not resolved:
        return []

    merged: list[tuple[int, int, str]] = [resolved[0]]
    for s_ms, e_ms, spk in resolved[1:]:
        prev_s, prev_e, prev_spk = merged[-1]
        if prev_spk == spk and s_ms - prev_e <= 300:
            merged[-1] = (prev_s, e_ms, prev_spk)
        else:
            merged.append((s_ms, e_ms, spk))

    first_s, first_e, first_spk = merged[0]
    merged[0] = (utt_start, first_e, first_spk)

    for i in range(len(merged) - 1):
        ls, le, lspk = merged[i]
        rs, re_, rspk = merged[i + 1]
        if rs > le:
            mid = (le + rs) // 2
            merged[i] = (ls, mid, lspk)
            merged[i + 1] = (mid, re_, rspk)

    last_s, _, last_spk = merged[-1]
    merged[-1] = (last_s, utt_end, last_spk)

    while len(merged) > 1:
        short_idx = next((i for i, (s, e, _) in enumerate(merged) if (e - s) < min_piece_ms), None)
        if short_idx is None:
            break
        ss, se, _ = merged[short_idx]
        if short_idx == 0:
            _, ne, nspk = merged[1]
            merged[1] = (ss, ne, nspk)
            merged.pop(0)
        elif short_idx == len(merged) - 1:
            ps, _, pspk = merged[-2]
            merged[-2] = (ps, se, pspk)
            merged.pop()
        else:
            ps, pe, pspk = merged[short_idx - 1]
            ns, ne, nspk = merged[short_idx + 1]
            if (pe - ps) >= (ne - ns):
                merged[short_idx - 1] = (ps, se, pspk)
            else:
                merged[short_idx + 1] = (ss, ne, nspk)
            merged.pop(short_idx)

    collapsed: list[tuple[int, int, str]] = [merged[0]]
    for s_ms, e_ms, spk in merged[1:]:
        prev_s, _, prev_spk = collapsed[-1]
        if prev_spk == spk:
            collapsed[-1] = (prev_s, e_ms, prev_spk)
        else:
            collapsed.append((s_ms, e_ms, spk))

    return collapsed


def assign_speakers_to_utterances(
    utterances: list[Utterance],
    turns: list[tuple[int, int, str]],
    speaker_map: dict[str, str],
    default_speaker: str = "Far",
    min_overlap_ratio: float = 0.80,
) -> list[Utterance]:
    """Align diarization speaker turns (start_ms, end_ms, speaker_id) to VAD utterances."""
    if not utterances:
        return []
    if not turns:
        return [
            u.model_copy(update={"speaker": u.speaker or default_speaker})
            for u in utterances
        ]

    sorted_turns = sorted(turns, key=lambda t: (t[0], t[1]))
    result: list[Utterance] = []

    def _label(raw_spk: str) -> str:
        return speaker_map.get(raw_spk, raw_spk)

    for utt in utterances:
        by_speaker: dict[str, int] = defaultdict(int)
        overlapping: list[tuple[int, int, str]] = []
        for ts, te, spk in sorted_turns:
            ov = _overlap_ms(utt.start_ms, utt.end_ms, ts, te)
            if ov > 0:
                by_speaker[spk] += ov
                overlapping.append((max(utt.start_ms, ts), min(utt.end_ms, te), spk))

        if not by_speaker:
            result.append(
                utt.model_copy(update={"speaker": utt.speaker or default_speaker})
            )
            continue

        top_spk, top_ov = max(by_speaker.items(), key=lambda item: item[1])
        total_ov = sum(by_speaker.values())
        ratio = top_ov / max(1, total_ov)

        if ratio >= min_overlap_ratio or len(overlapping) == 1:
            result.append(utt.model_copy(update={"speaker": _label(top_spk)}))
            continue

        sub_segs = _build_contiguous_subsegments(utt.start_ms, utt.end_ms, overlapping)
        if len(sub_segs) == 1:
            result.append(utt.model_copy(update={"speaker": _label(sub_segs[0][2])}))
            continue

        for s_ms, e_ms, spk in sub_segs:
            result.append(
                Utterance(
                    utt_id="",
                    start_ms=s_ms,
                    end_ms=e_ms,
                    duration_ms=e_ms - s_ms,
                    gap_before_ms=0,
                    forced_split=True,
                    audio_channel=utt.audio_channel,
                    speaker=_label(spk),
                )
            )

    final_list: list[Utterance] = []
    prev_end = 0
    for idx, u in enumerate(result, start=1):
        gap = u.start_ms - prev_end if idx > 1 else u.start_ms
        final_list.append(
            u.model_copy(update={"utt_id": f"utt_{idx:05d}", "gap_before_ms": max(0, gap)})
        )
        prev_end = max(prev_end, u.end_ms)
    return final_list


def run_diarization(workspace: Path, cfg: PipelineConfig) -> list[Utterance]:
    """Run optional pyannote 3.x diarization with GPU preflight and settings fingerprint."""
    vad_path = workspace / "work" / "vad_utterances.jsonl"
    if not vad_path.exists():
        raise FileNotFoundError(f"Missing {vad_path}. Run `interview-pipe preprocess` first.")
    utterances = [Utterance.model_validate(r) for r in read_jsonl(vad_path)]

    manifest = load_manifest(workspace)
    preprocess_fp = manifest.stages.get("preprocess", {}).get("fingerprint", "")
    settings_fp = compute_diarization_settings_fingerprint(cfg)

    out_path = workspace / "work" / "diarized_utterances.jsonl"
    if not cfg.diarization.enabled or cfg.audio.stereo_speaker_split:
        labeled = [
            u.model_copy(update={"speaker": u.speaker or cfg.audio.default_speaker})
            for u in utterances
        ]
        write_jsonl_atomic(out_path, [u.model_dump() for u in labeled])

        def _record_skip(m: Any) -> None:
            m.stages["diarize"] = {
                "enabled": False,
                "reason": "stereo_speaker_split" if cfg.audio.stereo_speaker_split else "disabled",
                "preprocess_fingerprint": preprocess_fp,
                "settings_fingerprint": settings_fp,
                "utterance_count": len(labeled),
            }

        update_manifest(workspace, _record_skip)
        return labeled

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "pyannote.audio (<4.0) is not installed. Install with: pip install -e \".[diarize]\" "
            "or set diarization.enabled: false in config.yaml."
        ) from exc

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        ensure_gpu_ready(cfg, device="cuda", min_free_vram_mib=2500)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    pipeline = Pipeline.from_pretrained(cfg.diarization.model, use_auth_token=hf_token)
    if use_cuda:
        pipeline.to(torch.device("cuda"))

    try:
        kwargs: dict[str, Any] = {}
        if cfg.diarization.num_speakers is not None:
            kwargs["num_speakers"] = cfg.diarization.num_speakers
        diarization = pipeline(str(workspace / "audio" / "master_16k.wav"), **kwargs)
        turns: list[tuple[int, int, str]] = [
            (int(round(turn.start * 1000)), int(round(turn.end * 1000)), str(speaker))
            for turn, _, speaker in diarization.itertracks(yield_label=True)
        ]
    finally:
        del pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aligned = assign_speakers_to_utterances(
        utterances=utterances,
        turns=turns,
        speaker_map=cfg.diarization.speaker_map,
        default_speaker=cfg.audio.default_speaker,
        min_overlap_ratio=cfg.diarization.min_overlap_ratio,
    )
    write_jsonl_atomic(out_path, [u.model_dump() for u in aligned])

    def _record_done(m: Any) -> None:
        m.stages["diarize"] = {
            "enabled": True,
            "model": cfg.diarization.model,
            "preprocess_fingerprint": preprocess_fp,
            "settings_fingerprint": settings_fp,
            "turns": len(turns),
            "utterance_count": len(aligned),
        }

    update_manifest(workspace, _record_done)
    return aligned


def preview_speakers(
    workspace: Path,
    samples_per_speaker: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Return representative timestamp samples per speaker to assist speaker_map setup."""
    path = workspace / "work" / "diarized_utterances.jsonl"
    if not path.exists():
        path = workspace / "work" / "vad_utterances.jsonl"
    if not path.exists():
        raise FileNotFoundError("No utterances found. Run preprocess/diarize first.")

    grouped: dict[str, list[Utterance]] = defaultdict(list)
    for row in read_jsonl(path):
        u = Utterance.model_validate(row)
        grouped[u.speaker or "UNKNOWN"].append(u)

    preview: dict[str, list[dict[str, Any]]] = {}
    for spk, items in sorted(grouped.items()):
        ranked = sorted(items, key=lambda u: u.duration_ms, reverse=True)
        chosen = sorted(ranked[:samples_per_speaker], key=lambda u: u.start_ms)
        preview[spk] = [
            {
                "utt_id": u.utt_id,
                "start": format_timestamp_mmss(u.start_ms),
                "end": format_timestamp_mmss(u.end_ms),
                "duration_s": round(u.duration_ms / 1000, 1),
                "text": u.text[:120],
            }
            for u in chosen
        ]
    return preview
