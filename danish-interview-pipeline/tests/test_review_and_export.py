from __future__ import annotations

from pathlib import Path

import pytest

from interview_pipe.config import init_workspace, load_config
from interview_pipe.export import ExportValidationError, run_export, scan_unresolved_markers
from interview_pipe.models import Block, QAReport, Utterance
from interview_pipe.review import generate_review_pack
from interview_pipe.utils import atomic_write_json, atomic_write_text


def _seed_block_and_polished(ws: Path, idx: int, polished_md: str) -> None:
    bid = f"block_{idx:03d}"
    blk = Block(
        block_id=bid,
        index=idx,
        start_ms=idx * 60_000,
        end_ms=idx * 60_000 + 30_000,
        word_count=10,
        utterances=[
            Utterance(
                utt_id=f"utt_{idx + 1:05d}",
                start_ms=idx * 60_000,
                end_ms=idx * 60_000 + 30_000,
                duration_ms=30_000,
                speaker="Far",
                text="Vi boede i Vester Nebel i 1965.",
                secondary_text="Vi boede i Vester Næbel i 1965.",
                agreement_score=0.72,
            )
        ],
    )
    atomic_write_json(ws / "blocks" / f"{bid}.json", blk.model_dump())
    atomic_write_text(ws / "polished" / f"{bid}.md", polished_md)
    qa = QAReport(
        block_id=bid,
        prompt_hash="hash1",
        model="munin",
        raw_words=7,
        polished_words=7,
        word_ratio=1.0,
        uncertainty_count=polished_md.count("[?]"),
        has_anchors=True,
        passed=True,
    )
    atomic_write_json(ws / "polished" / f"{bid}.qa.json", qa.model_dump())


def test_review_pack_generates_audio_jump_html_and_protects_final_md(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    _seed_block_and_polished(
        tmp_path,
        0,
        "<!-- 00:00 --> **Far:** Vi boede i [?] i 1965.\n",
    )

    res1 = generate_review_pack(tmp_path, cfg)
    assert len(res1["initialized_finals"]) == 1
    html_page = res1["html_pages"][0].read_text(encoding="utf-8")
    assert 'src="../audio/master_16k.wav"' in html_page
    assert "seekAudio(0)" in html_page
    assert 'mark class="uncertain"' in html_page
    assert "ALT (0.72):" in html_page

    # Human edits final Markdown; regenerating review pack must NOT overwrite it
    final_md = tmp_path / "review" / "block_000_final.md"
    final_md.write_text("<!-- 00:00 --> **Far:** Vi boede i Vester Nebel i 1965.\n", encoding="utf-8")
    res2 = generate_review_pack(tmp_path, cfg)
    assert res2["initialized_finals"] == []
    assert "Vester Nebel" in final_md.read_text(encoding="utf-8")


def test_export_blocks_missing_and_unresolved_then_succeeds(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    _seed_block_and_polished(tmp_path, 0, "<!-- 00:00 --> **Far:** Første del i 1965.\n")
    _seed_block_and_polished(tmp_path, 1, "<!-- 01:00 --> **Far:** Anden del [?] i 1968.\n")

    # Only block_000 reviewed -> missing block_001
    atomic_write_text(
        tmp_path / "review" / "block_000_final.md",
        "<!-- 00:00 --> **Far:** Første del i 1965.\n",
    )
    with pytest.raises(ExportValidationError, match="block_001_final.md"):
        run_export(tmp_path, cfg)

    # Add block_001 with [?] -> blocked unless --allow-unresolved
    atomic_write_text(
        tmp_path / "review" / "block_001_final.md",
        "<!-- 01:00 --> **Far:** Anden del [?] i 1968.\n",
    )
    findings = scan_unresolved_markers("<!-- 01:00 --> **Far:** Anden del [?] i 1968.\n")
    assert findings == [{"line": 1, "timestamp": "01:00", "excerpt": "<!-- 01:00 --> **Far:** Anden del [?] i 1968."}]

    with pytest.raises(ExportValidationError, match="unresolved"):
        run_export(tmp_path, cfg)

    # Allow unresolved produces both editions
    res_allow = run_export(tmp_path, cfg, allow_unresolved=True)
    assert res_allow["unresolved_count"] == 1
    assert "<!--" not in res_allow["reader_md"].read_text(encoding="utf-8")
    assert "[01:00]" in res_allow["archive_md"].read_text(encoding="utf-8")

    # Resolve [?] -> strict export succeeds cleanly
    atomic_write_text(
        tmp_path / "review" / "block_001_final.md",
        "<!-- 01:00 --> **Far:** Anden del i Kolding i 1968.\n",
    )
    res_clean = run_export(tmp_path, cfg)
    assert res_clean["unresolved_count"] == 0
    assert res_clean["blocks"] == 2
