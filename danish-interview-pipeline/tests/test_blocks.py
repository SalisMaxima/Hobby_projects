from __future__ import annotations

from interview_pipe.blocks import build_semantic_blocks
from interview_pipe.models import BlocksConfig, Utterance


def _utt(idx: int, words: int, gap_ms: int = 200, speaker: str = "Far", end_punct: str = ".") -> Utterance:
    text = " ".join(["ord"] * words) + end_punct
    start_ms = idx * 10_000
    return Utterance(
        utt_id=f"utt_{idx:05d}",
        start_ms=start_ms,
        end_ms=start_ms + 5000,
        duration_ms=5000,
        gap_before_ms=gap_ms,
        speaker=speaker,
        text=text,
    )


def test_build_semantic_blocks_prefers_pause_and_speaker_change() -> None:
    cfg = BlocksConfig(
        target_min_words=40,
        target_max_words=60,
        hard_max_words=80,
        preferred_pause_ms=1500,
        prev_context_utterances=2,
    )
    utts = [
        _utt(1, 25),
        _utt(2, 20),  # 45 words (in range, small gap)
        _utt(3, 15, gap_ms=2500, speaker="Interviewer"),  # strong break BEFORE utt 3
        _utt(4, 25, speaker="Far"),
        _utt(5, 25, speaker="Far"),
    ]
    blocks = build_semantic_blocks(utts, cfg)
    assert len(blocks) == 2
    # Should split cleanly right before the long pause + speaker change at utt 3
    assert [u.utt_id for u in blocks[0].utterances] == ["utt_00001", "utt_00002"]
    assert blocks[1].utterances[0].utt_id == "utt_00003"
    assert blocks[1].prev_context_raw != ""
    assert "utt_00002" not in blocks[1].prev_context_raw  # formatted as [MM:SS] Speaker: text
    assert blocks[0].word_count <= cfg.hard_max_words
    assert blocks[1].word_count <= cfg.hard_max_words
