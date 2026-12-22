from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from interview_pipe.audio import (
    SAMPLE_RATE,
    build_ffmpeg_normalize_cmd,
    find_lowest_rms_split_ms,
    merge_and_cap_segments,
    normalize_audio,
)
from interview_pipe.config import init_workspace, load_config, update_manifest
from interview_pipe.diarize import assign_speakers_to_utterances
from interview_pipe.models import AudioConfig, Utterance, VadConfig
from interview_pipe.preflight import PreflightError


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


def test_normalize_audio_verifies_source_sha256_before_ffmpeg(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    src = tmp_path / cfg.audio.source_file
    src.write_bytes(b"new-mutated-audio")
    update_manifest(tmp_path, lambda m: setattr(m, "source_sha256", "deadbeef"))

    with (
        patch("subprocess.run") as mock_run,
        pytest.raises(PreflightError, match="SHA-256 mismatch"),
    ):
        normalize_audio(tmp_path, cfg)
    mock_run.assert_not_called()


def test_merge_short_segments_and_hard_cap_at_28s() -> None:
    vad_cfg = VadConfig(
        target_min_utterance_s=8.0,
        max_utterance_s=28.0,
        merge_gap_ms=1200,
    )
    total_samples = 60 * SAMPLE_RATE
    t = np.arange(total_samples, dtype=np.float32) / SAMPLE_RATE
    samples = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    samples[int(30.7 * SAMPLE_RATE) : int(31.3 * SAMPLE_RATE)] = 0.0005

    raw_segments = [
        (1000, 3500),
        (4000, 7000),
        (9000, 50000),
    ]
    split_ms = find_lowest_rms_split_ms(samples, SAMPLE_RATE, 9000, 50000)
    assert 30_400 <= split_ms <= 31_600

    utts = merge_and_cap_segments(raw_segments, samples, SAMPLE_RATE, vad_cfg, audio_channel=1)
    assert len(utts) >= 3
    assert utts[0].start_ms == 1000 and utts[0].end_ms == 7000
    assert all(u.duration_ms <= 28_000 for u in utts)
    assert all(u.audio_channel == 1 for u in utts)
    assert any(u.forced_split for u in utts)


def test_assign_speakers_preserves_full_vad_span_with_no_dropped_edges() -> None:
    utts = [
        Utterance(utt_id="utt_00001", start_ms=0, end_ms=10_000, duration_ms=10_000),
    ]
    # Turns leave leading (0-1s), interior (4.8-5.2s), and trailing (9-10s) gaps plus a tiny sliver
    turns = [
        (1_000, 4_800, "SPEAKER_00"),
        (4_800, 4_950, "SPEAKER_01"),  # 150 ms sliver -> must be absorbed, not dropped
        (5_200, 9_000, "SPEAKER_01"),
    ]
    aligned = assign_speakers_to_utterances(
        utts,
        turns,
        speaker_map={"SPEAKER_00": "Far", "SPEAKER_01": "Interviewer"},
        min_overlap_ratio=0.80,
    )
    assert len(aligned) == 2
    assert aligned[0].start_ms == 0
    assert aligned[-1].end_ms == 10_000
    # Contiguous coverage: zero gaps or dropped milliseconds
    assert aligned[0].end_ms == aligned[1].start_ms
    assert sum(u.duration_ms for u in aligned) == 10_000
    assert aligned[0].speaker == "Far"
    assert aligned[1].speaker == "Interviewer"


def test_run_preprocess_stages_wavs_and_invalidates_downstream(tmp_path: Path) -> None:
    import soundfile as sf

    from interview_pipe.audio import run_preprocess
    from interview_pipe.config import load_manifest

    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    (tmp_path / cfg.audio.source_file).write_bytes(b"src-audio")
    live_wav = tmp_path / "audio" / "master_16k.wav"
    sf.write(live_wav, np.full(SAMPLE_RATE, 0.2, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")
    old_bytes = live_wav.read_bytes()

    # Failure during VAD must NOT overwrite existing master_16k.wav
    def _fake_norm(ws: Path, c: object, pilot_seconds: int | None = None, stage_prefix: str = "") -> list[Path]:
        sp = ws / "audio" / f"{stage_prefix}master_16k.wav"
        sf.write(sp, np.full(SAMPLE_RATE, 0.5, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")
        return [sp]

    with (
        patch("interview_pipe.audio.normalize_audio", side_effect=_fake_norm),
        patch("interview_pipe.audio.run_silero_vad", side_effect=RuntimeError("vad boom")),
        pytest.raises(RuntimeError, match="vad boom"),
    ):
        run_preprocess(tmp_path, cfg)
    assert live_wav.read_bytes() == old_bytes

    # Reviewed/approved workspace blocks reprocessing without force_reprocess=True
    (tmp_path / "review" / "block_000_final.md").write_text("edited\n", encoding="utf-8")
    update_manifest(
        tmp_path,
        lambda m: (
            m.stages.__setitem__("blocks", {"block_count": 1}),
            m.approved_blocks.__setitem__("block_000", "oldhash"),
        ),
    )
    with pytest.raises(RuntimeError, match="reviewed or approved"):
        run_preprocess(tmp_path, cfg)

    # force_reprocess=True publishes staged WAV and invalidates downstream stages + approvals
    fake_utt = Utterance(utt_id="utt_00001", start_ms=0, end_ms=1000, duration_ms=1000)
    with (
        patch("interview_pipe.audio.normalize_audio", side_effect=_fake_norm),
        patch("interview_pipe.audio.run_silero_vad", return_value=[fake_utt]),
    ):
        run_preprocess(tmp_path, cfg, force_reprocess=True)
    assert live_wav.read_bytes() != old_bytes
    m = load_manifest(tmp_path)
    assert "blocks" not in m.stages
    assert m.approved_blocks == {}
    assert (tmp_path / "review" / "block_000_final.md").read_text(encoding="utf-8") == "edited\n"
