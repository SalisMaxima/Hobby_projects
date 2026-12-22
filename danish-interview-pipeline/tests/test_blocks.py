from __future__ import annotations

from pathlib import Path

import pytest

from interview_pipe.blocks import build_semantic_blocks, write_blocks_from_workspace
from interview_pipe.config import init_workspace, load_config, load_manifest, update_manifest
from interview_pipe.models import BlocksConfig, Utterance
from interview_pipe.utils import atomic_write_text, write_jsonl_atomic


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
        _utt(2, 20),
        _utt(3, 15, gap_ms=2500, speaker="Interviewer"),
        _utt(4, 25, speaker="Far"),
        _utt(5, 25, speaker="Far"),
    ]
    blocks = build_semantic_blocks(utts, cfg)
    assert len(blocks) == 2
    assert [u.utt_id for u in blocks[0].utterances] == ["utt_00001", "utt_00002"]
    assert blocks[1].utterances[0].utt_id == "utt_00003"
    assert blocks[1].prev_context_raw != ""
    assert all(b.content_hash for b in blocks)
    assert blocks[0].word_count <= cfg.hard_max_words
    assert blocks[1].word_count <= cfg.hard_max_words


def test_write_blocks_guards_rebuild_after_review_and_clears_stale_approvals(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    u1 = _utt(1, 20)
    write_jsonl_atomic(tmp_path / "asr" / "edda_utterances.jsonl", [u1.model_dump()])
    blocks1 = write_blocks_from_workspace(tmp_path, cfg)
    assert len(blocks1) == 1

    # Simulate human review + approval
    reviewed_path = tmp_path / "review" / "block_000_final.md"
    human_edit = "<!-- 00:10 --> **Far:** Mine håndredigerede noter.\n"
    atomic_write_text(reviewed_path, human_edit)
    update_manifest(tmp_path, lambda m: m.approved_blocks.__setitem__("block_000", blocks1[0].content_hash))

    # Change utterance text -> rebuilding without force_rebuild must fail
    u1_mod = u1.model_copy(update={"text": u1.text + " ekstra ord."})
    write_jsonl_atomic(tmp_path / "asr" / "edda_utterances.jsonl", [u1_mod.model_dump()])
    with pytest.raises(RuntimeError, match="after review/approval has begun"):
        write_blocks_from_workspace(tmp_path, cfg)

    # With force_rebuild=True, blocks rebuild, human edit stays intact, stale approval cleared
    write_blocks_from_workspace(tmp_path, cfg, force_rebuild=True)
    assert reviewed_path.read_text(encoding="utf-8") == human_edit
    assert "block_000" not in load_manifest(tmp_path).approved_blocks


def test_build_semantic_blocks_rejects_oversized_first_utterance() -> None:
    cfg = BlocksConfig(target_min_words=10, target_max_words=20, hard_max_words=25)
    with pytest.raises(ValueError, match="exceeding blocks.hard_max_words=25"):
        build_semantic_blocks([_utt(1, 30)], cfg)


def test_build_semantic_blocks_uses_max_end_ms_for_overlapping_stereo() -> None:
    cfg = BlocksConfig(target_min_words=10, target_max_words=50, hard_max_words=100)
    u0 = Utterance(utt_id="utt_00001", start_ms=0, end_ms=28_000, duration_ms=28_000, speaker="Far", text="lang tale her")
    u1 = Utterance(utt_id="utt_00002", start_ms=10_000, end_ms=11_000, duration_ms=1_000, speaker="Interviewer", text="ja")
    blocks = build_semantic_blocks([u0, u1], cfg)
    assert len(blocks) == 1
    assert blocks[0].start_ms == 0
    assert blocks[0].end_ms == 28_000
