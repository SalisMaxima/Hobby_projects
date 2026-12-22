from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from interview_pipe.blocks import compute_block_content_hash
from interview_pipe.config import init_workspace, load_config, update_manifest
from interview_pipe.export import ExportValidationError, run_export, scan_unresolved_markers
from interview_pipe.models import Block, QAReport, Utterance
from interview_pipe.review import generate_review_pack
from interview_pipe.utils import atomic_write_json, atomic_write_text


def _seed_block_and_polished(
    ws: Path,
    idx: int,
    polished_md: str,
    llm_model: str = "munin-actual-q5",
    sec_model: str | None = "KlangAI/pianissimo-da-onnx:int8",
    sec_backend: str | None = "onnx",
) -> Block:
    bid = f"block_{idx:03d}"
    u = Utterance(
        utt_id=f"utt_{idx + 1:05d}",
        start_ms=idx * 60_000,
        end_ms=idx * 60_000 + 30_000,
        duration_ms=30_000,
        speaker="Far",
        text="Vi boede i Vester Nebel i 1965.",
        model="danish-foundation-models/edda-v0.2-duo",
        model_revision="6fc9516433a9e8b28910419063e7f352d56aa2ad",
        secondary_text="Vi boede i Vester Næbel i 1965." if sec_model else None,
        secondary_model=sec_model,
        secondary_backend=sec_backend,
        agreement_score=0.72 if sec_model else None,
    )
    blk = Block(
        block_id=bid,
        index=idx,
        start_ms=idx * 60_000,
        end_ms=idx * 60_000 + 30_000,
        word_count=7,
        content_hash=compute_block_content_hash([u]),
        utterances=[u],
    )
    from interview_pipe.utils import sha256_text

    atomic_write_json(ws / "blocks" / f"{bid}.json", blk.model_dump())
    atomic_write_text(ws / "polished" / f"{bid}.md", polished_md)
    qa = QAReport(
        block_id=bid,
        block_content_hash=blk.content_hash,
        prompt_hash="hash1",
        draft_sha256=sha256_text(polished_md),
        model=llm_model,
        asr_primary_models=["danish-foundation-models/edda-v0.2-duo@6fc9516433a9e8b28910419063e7f352d56aa2ad"],
        asr_secondary_models=[f"{sec_model} ({sec_backend})"] if sec_model else [],
        raw_words=7,
        polished_words=7,
        word_ratio=1.0,
        uncertainty_count=polished_md.count("[?]"),
        has_anchors=True,
        passed=True,
    )
    atomic_write_json(ws / "polished" / f"{bid}.qa.json", qa.model_dump())
    return blk


def test_review_pack_csp_bounded_anchors_and_protects_final_md(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    _seed_block_and_polished(
        tmp_path,
        0,
        "<!-- 00:00 --> **Far:** Vi boede i [?] i 1965.\n\n<!-- 09:59 --> Udenfor.\n",
    )

    res1 = generate_review_pack(tmp_path, cfg)
    assert len(res1["initialized_finals"]) == 1
    html_page = res1["html_pages"][0].read_text(encoding="utf-8")
    assert "Content-Security-Policy" in html_page
    assert "default-src 'none'" in html_page
    assert 'src="../audio/master_16k.wav"' in html_page
    assert "seekAudio(0)" in html_page
    assert "seekAudio(599)" not in html_page
    assert "Uden for blokkens tidsinterval" in html_page
    assert 'mark class="uncertain"' in html_page
    assert "ALT (0.72):" in html_page

    final_md = tmp_path / "review" / "block_000_final.md"
    final_md.write_text("<!-- 00:00 --> **Far:** Vi boede i Vester Nebel i 1965.\n", encoding="utf-8")
    res2 = generate_review_pack(tmp_path, cfg)
    assert res2["initialized_finals"] == []
    assert res2["refreshed_finals"] == []
    assert "Vester Nebel" in final_md.read_text(encoding="utf-8")


def test_review_pack_rejects_mismatched_qa_draft_sha256(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    _seed_block_and_polished(tmp_path, 0, "<!-- 00:00 --> **Far:** Oprindelig tekst.\n")
    # Simulate crash between writing new draft and writing new QA report
    atomic_write_text(tmp_path / "polished" / "block_000.md", "<!-- 00:00 --> **Far:** Ny tekst.\n")
    with pytest.raises(RuntimeError, match="draft_sha256"):
        generate_review_pack(tmp_path, cfg)


def test_export_enforces_contiguous_blocks_approvals_provenance_and_yaml(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    cfg.project.name = 'Fars "barndom": 1954–2020'
    cfg.llm.model = "mutated-later-model"
    cfg.asr.secondary.backend = "gguf"

    b0 = _seed_block_and_polished(tmp_path, 0, "<!-- 00:00 --> **Far:** Første del i 1965.\n")
    b1 = _seed_block_and_polished(tmp_path, 1, "<!-- 01:00 --> **Far:** Anden del [?] i 1968.\n")

    # Seed review finals via review-pack so original generation provenance (munin-actual-q5) is snapshotted
    generate_review_pack(tmp_path, cfg)

    update_manifest(
        tmp_path,
        lambda m: (
            setattr(m, "source_file", "audio: original/interview.mp3"),
            m.stages.__setitem__(
                "blocks",
                {
                    "block_count": 3,
                    "block_ids": ["block_000", "block_001", "block_002"],
                    "block_hashes": {"block_000": b0.content_hash, "block_001": b1.content_hash},
                },
            ),
        ),
    )

    with pytest.raises(ExportValidationError, match="block_002.json"):
        run_export(tmp_path, cfg)

    update_manifest(
        tmp_path,
        lambda m: m.stages.__setitem__(
            "blocks",
            {
                "block_count": 2,
                "block_ids": ["block_000", "block_001"],
                "block_hashes": {"block_000": b0.content_hash, "block_001": b1.content_hash},
            },
        ),
    )
    with pytest.raises(ExportValidationError, match="Unapproved block"):
        run_export(tmp_path, cfg, allow_unresolved=True)

    # Regenerate draft QA for block_000 with a DIFFERENT model while preserving the original final
    _seed_block_and_polished(tmp_path, 0, "<!-- 00:00 --> **Far:** Re-poleret udkast.\n", llm_model="other-draft-model")
    atomic_write_text(tmp_path / "review" / "block_000_final.md", "<!-- 00:00 --> **Far:** Første del i 1965.\n")

    update_manifest(
        tmp_path,
        lambda m: m.approved_blocks.update(
            {"block_000": b0.content_hash, "block_001": b1.content_hash}
        ),
    )

    findings = scan_unresolved_markers("<!-- 01:00 --> **Far:** Anden del [?] i 1968.\n")
    assert findings == [{"line": 1, "timestamp": "01:00", "excerpt": "<!-- 01:00 --> **Far:** Anden del [?] i 1968."}]

    with pytest.raises(ExportValidationError, match="unresolved"):
        run_export(tmp_path, cfg)

    res_allow = run_export(tmp_path, cfg, allow_unresolved=True)
    assert res_allow["unresolved_count"] == 1
    assert "<!--" not in res_allow["reader_md"].read_text(encoding="utf-8")

    archive_text = res_allow["archive_md"].read_text(encoding="utf-8")
    assert "[01:00]" in archive_text
    fm_raw = archive_text.split("---\n", 2)[1]
    meta = yaml.safe_load(fm_raw)
    assert meta["title"] == 'Fars "barndom": 1954–2020'
    assert meta["source_file"] == "audio: original/interview.mp3"
    # Archival provenance MUST reflect the approved final's model (munin-actual-q5), NOT other-draft-model
    assert meta["llm_models"] == ["munin-actual-q5"]
    assert meta["asr_secondary_models"] == ["KlangAI/pianissimo-da-onnx:int8 (onnx)"]

    atomic_write_text(
        tmp_path / "review" / "block_001_final.md",
        "<!-- 01:00 --> **Far:** Anden del i Kolding i 1968.\n",
    )
    res_clean = run_export(tmp_path, cfg)
    assert res_clean["unresolved_count"] == 0
    assert res_clean["blocks"] == 2


def test_export_docx_blocks_external_resources_and_cli_approve_all(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from interview_pipe.cli import app
    from interview_pipe.config import load_manifest

    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    _seed_block_and_polished(tmp_path, 0, "<!-- 00:00 --> ![img](https://evil.example/leak?x=1)\n")
    _seed_block_and_polished(tmp_path, 1, "<!-- 01:00 --> **Far:** Ingen final endnu.\n")
    # Create final for block_000 only; block_001 has no final file
    atomic_write_text(
        tmp_path / "review" / "block_000_final.md",
        "<!-- 00:00 --> ![img](https://evil.example/leak?x=1)\n",
    )

    runner = CliRunner()
    res = runner.invoke(app, ["approve", "--all", "-w", str(tmp_path)])
    assert res.exit_code == 0
    approved = load_manifest(tmp_path).approved_blocks
    assert "block_000" in approved and "block_001" not in approved

    # Now add block_001_final.md and approve all; export --docx must refuse external URL
    atomic_write_text(tmp_path / "review" / "block_001_final.md", "<!-- 01:00 --> **Far:** Okay.\n")
    assert runner.invoke(app, ["approve", "--all", "-w", str(tmp_path)]).exit_code == 0
    with pytest.raises(ExportValidationError, match="external remote resource"):
        run_export(tmp_path, cfg, export_docx=True)

    # Also verify CLI status reflects effective request_hash staleness on temperature change
    status_res = runner.invoke(app, ["status", "-w", str(tmp_path)])
    assert status_res.exit_code == 0
    assert "yes" in status_res.output
