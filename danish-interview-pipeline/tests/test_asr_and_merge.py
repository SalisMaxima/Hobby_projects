from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from interview_pipe.asr_edda import (
    resolve_utterance_wav,
    should_use_prev_prompt,
    transcribe_utterances_edda,
)
from interview_pipe.asr_pianissimo import compute_agreement_score, merge_asr_outputs
from interview_pipe.audio import SAMPLE_RATE
from interview_pipe.config import init_workspace, load_config, update_manifest
from interview_pipe.models import Utterance
from interview_pipe.utils import detect_repetition_loop, read_jsonl_resumable, write_jsonl_atomic


def test_should_use_prev_prompt_gating() -> None:
    prev_ok = Utterance(
        utt_id="utt_00001", start_ms=0, end_ms=5000, duration_ms=5000, speaker="Far", text="Hej med dig."
    )
    curr_same = Utterance(
        utt_id="utt_00002", start_ms=6500, end_ms=10000, duration_ms=3500, gap_before_ms=1500, speaker="Far"
    )
    curr_other_spk = curr_same.model_copy(update={"speaker": "Interviewer"})
    curr_big_gap = curr_same.model_copy(update={"gap_before_ms": 5000})
    prev_loop = prev_ok.model_copy(update={"warnings": ["repetition_detected"]})

    assert should_use_prev_prompt(None, curr_same, max_gap_ms=3000) is False
    assert should_use_prev_prompt(prev_ok, curr_same, max_gap_ms=3000) is True
    assert should_use_prev_prompt(prev_ok, curr_other_spk, max_gap_ms=3000) is False
    assert should_use_prev_prompt(prev_ok, curr_big_gap, max_gap_ms=3000) is False
    assert should_use_prev_prompt(prev_loop, curr_same, max_gap_ms=3000) is False


def test_transcribe_edda_resumes_retries_and_invalidates_on_change(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)

    wav_path = tmp_path / "audio" / "master_16k.wav"
    sf.write(wav_path, np.zeros(10 * SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")

    utts = [
        Utterance(utt_id="utt_00001", start_ms=0, end_ms=3000, duration_ms=3000, gap_before_ms=0, speaker="Far"),
        Utterance(utt_id="utt_00002", start_ms=3500, end_ms=6500, duration_ms=3000, gap_before_ms=500, speaker="Far"),
        Utterance(utt_id="utt_00003", start_ms=7000, end_ms=9500, duration_ms=2500, gap_before_ms=500, speaker="Interviewer"),
    ]
    write_jsonl_atomic(tmp_path / "work" / "diarized_utterances.jsonl", [u.model_dump() for u in utts])
    update_manifest(
        tmp_path,
        lambda m: (
            m.stages.__setitem__("preprocess", {"fingerprint": "fp1"}),
            m.stages.__setitem__("diarize", {"preprocess_fingerprint": "fp1"}),
        ),
    )

    calls: list[tuple[int, str | None]] = []

    def fake_transcribe(audio: np.ndarray, prompt: str | None) -> str:
        calls.append((len(audio), prompt))
        if len(calls) == 1:
            return "Jeg voksede op på gården."
        if len(calls) == 2:
            return "det var en god tid det var en god tid det var en god tid"
        if len(calls) == 3:
            return "Det var en rigtig god tid."
        return "Hvad husker du bedst?"

    results = transcribe_utterances_edda(tmp_path, cfg, transcriber_fn=fake_transcribe)
    assert len(results) == 3
    assert calls[0][1] is None
    assert calls[1][1] == "Jeg voksede op på gården."
    assert calls[2][1] is None
    assert calls[2][0] < calls[1][0]
    assert calls[3][1] is None
    assert "repetition_retried_clean" in results[1].warnings
    assert all(u.model_revision == cfg.asr.primary.revision for u in results)
    assert all(u.asr_fingerprint for u in results)

    # Identical resume makes ZERO calls
    calls.clear()
    results_resume = transcribe_utterances_edda(tmp_path, cfg, transcriber_fn=fake_transcribe)
    assert calls == []
    assert [u.text for u in results_resume] == [u.text for u in results]

    # Changing utt_00002's end boundary invalidates utt_00002 and downstream utt_00003
    utts[1] = utts[1].model_copy(update={"end_ms": 6800, "duration_ms": 3300})
    write_jsonl_atomic(tmp_path / "work" / "diarized_utterances.jsonl", [u.model_dump() for u in utts])
    calls.clear()
    transcribe_utterances_edda(tmp_path, cfg, transcriber_fn=lambda a, p: "Ny tekst.")
    # utt_00001 kept; utt_00002 and utt_00003 re-transcribed (cannot assert calls since lambda didn't append)
    final_rows = [Utterance.model_validate(r) for r in read_jsonl_resumable(tmp_path / "asr" / "edda_utterances.jsonl")[0]]
    assert final_rows[0].text == "Jeg voksede op på gården."
    assert final_rows[1].text == "Ny tekst."
    assert final_rows[2].text == "Ny tekst."


def test_stale_diarization_rejected_and_disabled_ignores_old_diarize(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    sf.write(tmp_path / "audio" / "master_16k.wav", np.zeros(4 * SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")

    vad_utt = Utterance(utt_id="utt_00001", start_ms=0, end_ms=2000, duration_ms=2000)
    diar_utt = Utterance(utt_id="utt_00001", start_ms=0, end_ms=2000, duration_ms=2000, speaker="OLD_PILOT")
    write_jsonl_atomic(tmp_path / "work" / "vad_utterances.jsonl", [vad_utt.model_dump()])
    write_jsonl_atomic(tmp_path / "work" / "diarized_utterances.jsonl", [diar_utt.model_dump()])

    update_manifest(
        tmp_path,
        lambda m: (
            m.stages.__setitem__("preprocess", {"fingerprint": "full_run_fp"}),
            m.stages.__setitem__("diarize", {"preprocess_fingerprint": "old_pilot_fp"}),
        ),
    )

    with pytest.raises(RuntimeError, match="stale relative to the latest preprocessing run"):
        transcribe_utterances_edda(tmp_path, cfg, transcriber_fn=lambda a, p: "Hej")

    # With diarization disabled, it MUST read vad_utterances.jsonl and ignore OLD_PILOT
    cfg.diarization.enabled = False
    res = transcribe_utterances_edda(tmp_path, cfg, transcriber_fn=lambda a, p: "Hej")
    assert res[0].speaker == cfg.audio.default_speaker


def test_stereo_channel_wav_selection_and_gpu_preflight_order(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    cfg.audio.stereo_speaker_split = True
    cfg.diarization.enabled = False

    # Put distinct amplitudes on ch0 (0.1) vs ch1 (0.8) so we prove the right WAV was sliced
    ch0 = tmp_path / "audio" / "master_ch0_16k.wav"
    ch1 = tmp_path / "audio" / "master_ch1_16k.wav"
    mix = tmp_path / "audio" / "master_16k.wav"
    sf.write(ch0, np.full(2 * SAMPLE_RATE, 0.1, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")
    sf.write(ch1, np.full(2 * SAMPLE_RATE, 0.8, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")
    sf.write(mix, np.full(2 * SAMPLE_RATE, 0.45, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")

    u0 = Utterance(utt_id="utt_00001", start_ms=0, end_ms=1000, duration_ms=1000, audio_channel=0, speaker="Far")
    u1 = Utterance(utt_id="utt_00002", start_ms=1000, end_ms=2000, duration_ms=1000, audio_channel=1, speaker="Interviewer")
    assert resolve_utterance_wav(tmp_path, u0) == ch0
    assert resolve_utterance_wav(tmp_path, u1) == ch1

    write_jsonl_atomic(tmp_path / "work" / "vad_utterances.jsonl", [u0.model_dump(), u1.model_dump()])
    means: list[float] = []

    def _check_slice(audio: np.ndarray, prompt: str | None) -> str:
        means.append(round(float(np.mean(audio)), 2))
        return "Okay."

    transcribe_utterances_edda(tmp_path, cfg, transcriber_fn=_check_slice)
    assert means == [0.1, 0.8]

    # When pending utterances exist and no fake transcriber_fn is passed, GPU preflight runs BEFORE load
    (tmp_path / "asr" / "edda_utterances.jsonl").unlink()
    with (
        patch("interview_pipe.asr_edda.ensure_asr_gpu_ready") as mock_gpu,
        patch(
            "interview_pipe.asr_edda._load_edda_transcriber",
            return_value=(lambda a, p: "Hej", lambda: None),
        ) as mock_load,
    ):
        transcribe_utterances_edda(tmp_path, cfg)
    mock_gpu.assert_called_once()
    mock_load.assert_called_once()

    # Subsequent cached run skips both GPU preflight and model load
    with (
        patch("interview_pipe.asr_edda.ensure_asr_gpu_ready") as mock_gpu2,
        patch("interview_pipe.asr_edda._load_edda_transcriber") as mock_load2,
    ):
        transcribe_utterances_edda(tmp_path, cfg)
    mock_gpu2.assert_not_called()
    mock_load2.assert_not_called()


def test_read_jsonl_resumable_recovers_torn_tail_but_rejects_mid_corruption(tmp_path: Path) -> None:
    p = tmp_path / "rows.jsonl"
    p.write_text('{"utt_id":"utt_00001"}\n{"utt_id":"utt_0000', encoding="utf-8")
    rows, recovered = read_jsonl_resumable(p)
    assert recovered is True
    assert rows == [{"utt_id": "utt_00001"}]
    assert p.read_text(encoding="utf-8") == '{"utt_id": "utt_00001"}\n'

    p_bad = tmp_path / "mid.jsonl"
    p_bad.write_text('{"utt_id":"utt_00001"}\n{BROKEN\n{"utt_id":"utt_00003"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupt JSONL line 2"):
        read_jsonl_resumable(p_bad)


def test_repetition_detector_and_dual_asr_merge() -> None:
    loop_txt = "og så kørte vi hjem og så kørte vi hjem og så kørte vi hjem"
    assert detect_repetition_loop(loop_txt) is not None
    assert detect_repetition_loop("Vi boede i Kolding fra 1962 til 1975.") is None

    score_same = compute_agreement_score("Vester Nebel i 1967.", "vester nebel i 1967")
    score_diff = compute_agreement_score("Vi kørte til Vester Næbel.", "Vi kørte til Vester Nebel.")
    assert score_same == 1.0
    assert 0.5 < score_diff < 0.9

    primary = [
        Utterance(utt_id="utt_00001", start_ms=0, end_ms=3000, duration_ms=3000, text="Vi boede i Vester Næbel.")
    ]
    merged = merge_asr_outputs(
        primary,
        {"utt_00001": "Vi boede i Vester Nebel."},
        secondary_model="KlangAI/pianissimo-da-onnx:int8",
        secondary_backend="onnx",
    )
    assert merged[0].secondary_text == "Vi boede i Vester Nebel."
    assert merged[0].secondary_model == "KlangAI/pianissimo-da-onnx:int8"
    assert merged[0].secondary_backend == "onnx"
    assert merged[0].agreement_score is not None and merged[0].agreement_score < 0.85
