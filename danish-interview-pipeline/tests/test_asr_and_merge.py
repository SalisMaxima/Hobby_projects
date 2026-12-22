from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from interview_pipe.asr_edda import should_use_prev_prompt, transcribe_utterances_edda
from interview_pipe.asr_pianissimo import compute_agreement_score, merge_asr_outputs
from interview_pipe.audio import SAMPLE_RATE
from interview_pipe.config import init_workspace, load_config
from interview_pipe.models import Utterance
from interview_pipe.utils import detect_repetition_loop, write_jsonl_atomic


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


def test_transcribe_edda_resumes_and_retries_repetition(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)

    # Write 10 s dummy master WAV
    wav_path = tmp_path / "audio" / "master_16k.wav"
    sf.write(wav_path, np.zeros(10 * SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, subtype="PCM_16")

    utts = [
        Utterance(utt_id="utt_00001", start_ms=0, end_ms=3000, duration_ms=3000, gap_before_ms=0, speaker="Far"),
        Utterance(utt_id="utt_00002", start_ms=3500, end_ms=6500, duration_ms=3000, gap_before_ms=500, speaker="Far"),
        Utterance(utt_id="utt_00003", start_ms=7000, end_ms=9500, duration_ms=2500, gap_before_ms=500, speaker="Interviewer"),
    ]
    write_jsonl_atomic(tmp_path / "work" / "diarized_utterances.jsonl", [u.model_dump() for u in utts])

    calls: list[tuple[int, str | None]] = []

    def fake_transcribe(audio: np.ndarray, prompt: str | None) -> str:
        calls.append((len(audio), prompt))
        if len(calls) == 1:
            return "Jeg voksede op på gården."
        if len(calls) == 2:
            return "det var en god tid det var en god tid det var en god tid"
        if len(calls) == 3:
            # Retry with trimmed audio and prompt=None succeeds cleanly
            return "Det var en rigtig god tid."
        return "Hvad husker du bedst?"

    results = transcribe_utterances_edda(tmp_path, cfg, transcriber_fn=fake_transcribe)
    assert len(results) == 3
    # Utterance 2 received utterance 1 as prompt, then retried with prompt=None
    assert calls[0][1] is None
    assert calls[1][1] == "Jeg voksede op på gården."
    assert calls[2][1] is None
    assert calls[2][0] < calls[1][0]  # trimmed silence
    # Utterance 3 had different speaker -> prompt must be reset to None
    assert calls[3][1] is None
    assert "repetition_retried_clean" in results[1].warnings

    # Re-running must resume and make ZERO additional calls
    calls.clear()
    results_resume = transcribe_utterances_edda(tmp_path, cfg, transcriber_fn=fake_transcribe)
    assert calls == []
    assert [u.text for u in results_resume] == [u.text for u in results]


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
    merged = merge_asr_outputs(primary, {"utt_00001": "Vi boede i Vester Nebel."})
    assert merged[0].secondary_text == "Vi boede i Vester Nebel."
    assert merged[0].agreement_score is not None
    assert merged[0].agreement_score < 0.85
