"""Stage 5: Contiguous completeness, approval, [?] guardrail, and YAML-serialized export."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import yaml

from .config import load_manifest
from .models import Block, PipelineConfig, QAReport, utc_now_iso
from .utils import atomic_write_text

_ANCHOR_RE = re.compile(r"<!--\s*((?:\d+:)?\d{2}:\d{2})\s*-->\s*")


class ExportValidationError(RuntimeError):
    """Raised when final export fails completeness, approval, or unresolved [?] checks."""


def scan_unresolved_markers(text: str) -> list[dict[str, Any]]:
    """Find every [?] marker with line number, excerpt, and nearest timestamp anchor."""
    findings: list[dict[str, Any]] = []
    nearest_ts = "00:00"
    for line_no, line in enumerate(text.splitlines(), start=1):
        anchors = _ANCHOR_RE.findall(line)
        if anchors:
            nearest_ts = anchors[-1]
        if "[?]" in line:
            findings.append(
                {
                    "line": line_no,
                    "timestamp": nearest_ts,
                    "excerpt": line.strip()[:140],
                }
            )
    return findings


def _strip_anchors_for_reader(text: str) -> str:
    cleaned = _ANCHOR_RE.sub("", text)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _visible_anchors_for_archive(text: str) -> str:
    return _ANCHOR_RE.sub(lambda m: f"[{m.group(1)}] ", text).strip()


def _expected_block_ids(blocks_dir: Path, blocks_meta: dict[str, Any]) -> list[str]:
    recorded_ids = blocks_meta.get("block_ids")
    recorded_count = blocks_meta.get("block_count")
    if isinstance(recorded_ids, list) and recorded_ids:
        return list(recorded_ids)
    if isinstance(recorded_count, int) and recorded_count > 0:
        return [f"block_{i:03d}" for i in range(recorded_count)]

    existing = sorted(p.stem for p in blocks_dir.glob("block_*.json"))
    if not existing:
        return []
    # Infer contiguous sequence from max index if manifest lacks block_count
    indices: list[int] = []
    for bid in existing:
        m = re.match(r"^block_(\d+)$", bid)
        if m:
            indices.append(int(m.group(1)))
    if indices:
        return [f"block_{i:03d}" for i in range(max(indices) + 1)]
    return existing


def run_export(
    workspace: Path,
    cfg: PipelineConfig,
    allow_unresolved: bool = False,
    export_docx: bool = False,
) -> dict[str, Any]:
    """Validate contiguous blocks, explicit approvals, and [?] markers, then export."""
    blocks_dir = workspace / "blocks"
    polished_dir = workspace / "polished"
    review_dir = workspace / "review"
    exports_dir = workspace / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(workspace)
    blocks_meta = manifest.stages.get("blocks", {})
    recorded_hashes: dict[str, str] = blocks_meta.get("block_hashes", {})

    expected_ids = _expected_block_ids(blocks_dir, blocks_meta)
    if not expected_ids:
        raise ExportValidationError(f"No blocks found in {blocks_dir}.")

    missing_block_jsons: list[str] = []
    hash_mismatches: list[str] = []
    missing_finals: list[str] = []
    unapproved: list[str] = []
    reviewed_texts: list[tuple[str, str]] = []
    unresolved_all: list[dict[str, Any]] = []

    asr_primary_models: set[str] = set()
    asr_secondary_models: set[str] = set()
    llm_models: set[str] = set()
    per_block_provenance: list[dict[str, Any]] = []

    for block_id in expected_ids:
        blk_path = blocks_dir / f"{block_id}.json"
        if not blk_path.exists():
            missing_block_jsons.append(block_id)
            continue

        block = Block.model_validate_json(blk_path.read_text(encoding="utf-8"))
        expected_hash = recorded_hashes.get(block_id, "")
        if expected_hash and block.content_hash and block.content_hash != expected_hash:
            hash_mismatches.append(block_id)

        final_path = review_dir / f"{block_id}_final.md"
        if not final_path.exists() or final_path.stat().st_size == 0:
            missing_finals.append(block_id)
            continue

        content = final_path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        if not content:
            missing_finals.append(block_id)
            continue

        # Explicit approval required (--allow-unresolved waives ONLY [?] markers)
        approved_val = manifest.approved_blocks.get(block_id)
        is_approved = approved_val is not None and (
            not block.content_hash or approved_val == block.content_hash
        )
        if not is_approved:
            unapproved.append(block_id)

        # Collect actual provenance recorded at generation time
        blk_prim: set[str] = set()
        blk_sec: set[str] = set()
        for u in block.utterances:
            if u.model:
                label = f"{u.model}@{u.model_revision}" if u.model_revision else u.model
                blk_prim.add(label)
                asr_primary_models.add(label)
            if u.secondary_model:
                slabel = (
                    f"{u.secondary_model} ({u.secondary_backend})"
                    if u.secondary_backend
                    else u.secondary_model
                )
                blk_sec.add(slabel)
                asr_secondary_models.add(slabel)

        blk_llm = ""
        qa_path = polished_dir / f"{block_id}.qa.json"
        if qa_path.exists():
            try:
                qa = QAReport.model_validate_json(qa_path.read_text(encoding="utf-8"))
                if qa.model:
                    blk_llm = qa.model
                    llm_models.add(qa.model)
                for pm in qa.asr_primary_models:
                    blk_prim.add(pm)
                    asr_primary_models.add(pm)
                for sm in qa.asr_secondary_models:
                    blk_sec.add(sm)
                    asr_secondary_models.add(sm)
            except ValueError:
                pass

        per_block_provenance.append(
            {
                "block_id": block_id,
                "content_hash": block.content_hash,
                "asr_primary": sorted(blk_prim),
                "asr_secondary": sorted(blk_sec),
                "llm_model": blk_llm or "unknown",
            }
        )

        reviewed_texts.append((block_id, content))
        for item in scan_unresolved_markers(content):
            unresolved_all.append({"block_id": block_id, **item})

    if missing_block_jsons:
        raise ExportValidationError(
            "Missing block JSON file(s) from expected contiguous sequence: "
            + ", ".join(f"{b}.json" for b in missing_block_jsons)
        )
    if hash_mismatches:
        raise ExportValidationError(
            "Block content hash mismatch against manifest for: " + ", ".join(hash_mismatches)
        )
    if missing_finals:
        raise ExportValidationError(
            "Missing or empty reviewed files in review/: "
            + ", ".join(f"{b}_final.md" for b in missing_finals)
        )
    if unapproved:
        raise ExportValidationError(
            "Unapproved block(s): "
            + ", ".join(unapproved)
            + ". Review them and run `interview-pipe approve <block_id>` (or `--all`) before exporting."
        )

    if unresolved_all and not allow_unresolved:
        details = "\n".join(
            f"  - {u['block_id']}_final.md:{u['line']} (ved {u['timestamp']}): {u['excerpt']}"
            for u in unresolved_all[:25]
        )
        extra = f"\n  ... og {len(unresolved_all) - 25} flere." if len(unresolved_all) > 25 else ""
        raise ExportValidationError(
            f"Found {len(unresolved_all)} unresolved [?] marker(s):\n{details}{extra}\n"
            "Resolve them in review/*_final.md or re-run with --allow-unresolved."
        )

    reader_body = "\n\n".join(_strip_anchors_for_reader(txt) for _, txt in reviewed_texts)
    reader_doc = f"# {cfg.project.name}\n\n{reader_body}\n"
    reader_path = exports_dir / "livshistorie_samlet.md"
    atomic_write_text(reader_path, reader_doc)

    metadata: dict[str, Any] = {
        "title": cfg.project.name,
        "exported_at": utc_now_iso(),
        "source_file": manifest.source_file,
        "source_sha256": manifest.source_sha256,
        "asr_primary_models": sorted(asr_primary_models),
        "asr_secondary_models": sorted(asr_secondary_models),
        "llm_models": sorted(llm_models),
        "block_count": len(reviewed_texts),
        "unresolved_markers": len(unresolved_all),
        "blocks": per_block_provenance,
    }
    archive_header = (
        "---\n"
        + yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True)
        + "---\n\n"
    )
    archive_body = "\n\n".join(
        f"## {block_id}\n\n{_visible_anchors_for_archive(txt)}"
        for block_id, txt in reviewed_texts
    )
    archive_path = exports_dir / "livshistorie_arkiv.md"
    atomic_write_text(
        archive_path,
        f"{archive_header}# {cfg.project.name} (Arkivudgave)\n\n{archive_body}\n",
    )

    docx_path: Path | None = None
    if export_docx:
        pandoc_bin = shutil.which("pandoc")
        if not pandoc_bin:
            raise RuntimeError(
                "pandoc not found on PATH. Install on Linux Mint with: sudo apt-get install -y pandoc"
            )
        docx_path = exports_dir / "livshistorie_samlet.docx"
        subprocess.run([pandoc_bin, str(reader_path), "-o", str(docx_path)], check=True)

    return {
        "reader_md": reader_path,
        "archive_md": archive_path,
        "docx": docx_path,
        "blocks": len(reviewed_texts),
        "unresolved_count": len(unresolved_all),
    }
