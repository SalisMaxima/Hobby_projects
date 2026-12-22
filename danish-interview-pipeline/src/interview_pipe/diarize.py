"""Optional speaker diarization (pyannote/speaker-diarization-3.1) and alignment."""

from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import load_manifest, save_manifest
from .models import PipelineConfig, Utterance
from .utils import format_timestamp_mmss, read_jsonl, write_jsonl_atomic


def _overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def assign_speakers_to_utterances(
    utterances: list[Utterance],
    turns: list[tuple[int, int, str]],
    speaker_map: dict[str, str],
    default_speaker: str = "Far",
    min_overlap_ratio: float = 0.80,
) -> list[Utterance]:
    """Align diarization speaker turns (start_ms, end_ms, speaker_id) to VAD utterances.

    If a VAD utterance crosses a speaker turn boundary (dominant overlap < min_overlap_ratio),
    it is split along overlapping speaker turn boundaries.
    """
    if not utterances:
        return []
    if not turns:
        return [
            u.model_copy(update={"speaker": u.speaker or default_speaker})
            for u in utterances
        ]

    sorted_turns = sorted(turns, key=lambda t: (t[0], t[1]))
    result: list[Utterance] = []
    counter = 1

    def _label(raw_spk: str) -> str:
        return speaker_map.get(raw_spk, raw_spk)

    for utt in utterances:
        dur = max(1, utt.end_ms - utt.start_ms)
        by_speaker: dict[str, int] = defaultdict(int)
        overlapping: list[tuple[int, int, str]] = []
        for ts, te, spk in sorted_turns:
            ov = _overlap_ms(utt.start_ms, utt.end_ms, ts, te)
            if ov > 0:
                by_speaker[spk] += ov
                overlapping.append((max(utt.start_ms, ts), min(utt.end_ms, te), spk))

        if not by_speaker:
            result.append(
                utt.model_copy(
                    update={
                        "utt_id": f"utt_{counter:05d}",
                        "speaker": utt.speaker or default_speaker,
                    }
                )
            )
            counter += 1
            continue

        top_spk, top_ov = max(by_speaker.items(), key=lambda item: item[1])
        total_ov = sum(by_speaker.values())
        ratio = top_ov / max(1, total_ov)

        if ratio >= min_overlap_ratio or len(overlapping) == 1:
            result.append(
                utt.model_copy(
                    update={
                        "utt_id": f"utt_{counter:05d}",
                        "speaker": _label(top_spk),
                    }
                )
            )
            counter += 1
            continue

        # Merge adjacent sub-segments with the same speaker inside this utterance
        sub_segs: list[tuple[int, int, str]] = []
        for s_ms, e_ms, spk in overlapping:
            if sub_segs and sub_segs[-1][2] == spk and s_ms - sub_segs[-1][1] <= 300:
                prev_s, _, _ = sub_segs[-1]
                sub_segs[-1] = (prev_s, e_ms, spk)
            else:
                sub_segs.append((s_ms, e_ms, spk))

        prev_end = result[-1].end_ms if result else 0
        for s_ms, e_ms, spk in sub_segs:
            if e_ms - s_ms < 250 and dur > 1000:
                continue
            gap = s_ms - prev_end if counter > 1 else s_ms
            result.append(
                Utterance(
                    utt_id=f"utt_{counter:05d}",
                    start_ms=s_ms,
                    end_ms=e_ms,
                    duration_ms=e_ms - s_ms,
                    gap_before_ms=max(0, gap),
                    forced_split=True,
                    speaker=_label(spk),
                )
            )
            prev_end = e_ms
            counter += 1

    # Recompute gap_before_ms cleanly in case any tiny slivers were skipped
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
    """Run optional pyannote diarization and write work/diarized_utterances.jsonl."""
    vad_path = workspace / "work" / "vad_utterances.jsonl"
    if not vad_path.exists():
        raise FileNotFoundError(f"Missing {vad_path}. Run `interview-pipe preprocess` first.")
    utterances = [Utterance.model_validate(r) for r in read_jsonl(vad_path)]

    out_path = workspace / "work" / "diarized_utterances.jsonl"
    if not cfg.diarization.enabled or cfg.audio.stereo_speaker_split:
        labeled = [
            u.model_copy(update={"speaker": u.speaker or cfg.audio.default_speaker})
            for u in utterances
        ]
        write_jsonl_atomic(out_path, [u.model_dump() for u in labeled])
        manifest = load_manifest(workspace)
        manifest.stages["diarize"] = {
            "enabled": False,
            "reason": "stereo_speaker_split" if cfg.audio.stereo_speaker_split else "disabled",
            "utterance_count": len(labeled),
        }
        save_manifest(workspace, manifest)
        return labeled

    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError(
            "pyannote.audio is not installed. Install with: pip install -e \".[diarize]\" "
            "or set diarization.enabled: false in config.yaml."
        ) from exc

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    pipeline = Pipeline.from_pretrained(cfg.diarization.model, use_auth_token=hf_token)
    if torch.cuda.is_available():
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

    manifest = load_manifest(workspace)
    manifest.stages["diarize"] = {
        "enabled": True,
        "model": cfg.diarization.model,
        "turns": len(turns),
        "utterance_count": len(aligned),
    }
    save_manifest(workspace, manifest)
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
        # Pick longest clear utterances spaced through the list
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
