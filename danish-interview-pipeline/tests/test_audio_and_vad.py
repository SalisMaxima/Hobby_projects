from __future__ import annotations

from pathlib import Path

import numpy as np

from interview_pipe.audio import (
    SAMPLE_RATE,
    build_ffmpeg_normalize_cmd,
    find_lowest_rms_split_ms,
    merge_and_cap_segments,
)
from interview_pipe.diarize import assign_speakers_to_utterances
from interview_pipe.models import AudioConfig, Utterance, VadConfig


def test_build_ffmpeg_normalize_cmd_standard_and_stereo_pilot(tmp_path: Path) -> None:
    cfg = AudioConfig(highpass_hz=80, loudnorm_target_i=-16.0)
    cmd = build_ffmpeg_normalize_cmd(
        tmp_path / "in.mp3", tmp_path / "out.wav", cfg, pilot_seconds=300
    )
    assert "-t" in cmd and "300" in cmd
    assert "-ar" in cmd and "16000" in cmd
    assert "-ac" in cmd and "1" in cmd
    af = cmd[cmd.index("-af") + 1]
    assert "highpass=f=80" in af
    assert "loudnorm=I=-16.0:TP=-1.5:LRA=11.0" in af

    cmd_ch1 = build_ffmpeg_normalize_cmd(
        tmp_path / "in.mp3", tmp_path / "ch1.wav", cfg, channel_index=1
    )
    af_ch1 = cmd_ch1[cmd_ch1.index("-af") + 1]
    assert af_ch1.startswith("pan=mono|c0=c1,")


def test_merge_short_segments_and_hard_cap_at_28s() -> None:
    vad_cfg = VadConfig(
        target_min_utterance_s=8.0,
        max_utterance_s=28.0,
        merge_gap_ms=1200,
    )
    # Construct 60 s signal with a loud sine wave except a quiet dip around 22.0 s
    total_samples = 60 * SAMPLE_RATE
    t = np.arange(total_samples, dtype=np.float32) / SAMPLE_RATE
    samples = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    samples[int(21.7 * SAMPLE_RATE) : int(22.3 * SAMPLE_RATE)] = 0.001

    raw_segments = [
        (1000, 3500),  # 2.5 s
        (4000, 7000),  # gap 500 ms -> merges with first (6 s total)
        (9000, 50000),  # 41 s continuous monologue -> must split near 22 s (9000 + 22000 = 31000)
    ]
    # Put the quiet dip at 31.0 s (9000 ms + 22000 ms)
    samples[int(30.7 * SAMPLE_RATE) : int(31.3 * SAMPLE_RATE)] = 0.0005

    split_ms = find_lowest_rms_split_ms(samples, SAMPLE_RATE, 9000, 50000)
    assert 30_400 <= split_ms <= 31_600

    utts = merge_and_cap_segments(raw_segments, samples, SAMPLE_RATE, vad_cfg)
    assert len(utts) >= 3
    assert utts[0].start_ms == 1000 and utts[0].end_ms == 7000
    assert all(u.duration_ms <= 28_000 for u in utts)
    assert any(u.forced_split for u in utts)


def test_assign_speakers_splits_cross_turn_utterance() -> None:
    utts = [
        Utterance(utt_id="utt_00001", start_ms=0, end_ms=10_000, duration_ms=10_000),
    ]
    turns = [
        (0, 5_000, "SPEAKER_00"),
        (5_000, 10_000, "SPEAKER_01"),
    ]
    aligned = assign_speakers_to_utterances(
        utts,
        turns,
        speaker_map={"SPEAKER_00": "Far", "SPEAKER_01": "Interviewer"},
        min_overlap_ratio=0.80,
    )
    assert len(aligned) == 2
    assert aligned[0].speaker == "Far"
    assert aligned[1].speaker == "Interviewer"
    assert aligned[0].forced_split is True
    assert aligned[1].forced_split is True
