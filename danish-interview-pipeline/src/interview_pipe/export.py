"""Stage 5: Completeness check, unresolved [?] guardrail, and final reader/archival export."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .config import load_manifest
from .models import PipelineConfig, utc_now_iso
from .utils import atomic_write_text

_ANCHOR_RE = re.compile(r"<!--\s*((?:\d+:)?\d{2}:\d{2})\s*-->\s*")


class ExportValidationError(RuntimeError):
    """Raised when final export fails completeness or unresolved [?] checks."""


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


def run_export(
    workspace: Path,
    cfg: PipelineConfig,
    allow_unresolved: bool = False,
    export_docx: bool = False,
) -> dict[str, Any]:
    """Validate reviewed blocks and assemble clean reader & archival Markdown (plus optional DOCX)."""
    blocks_dir = workspace / "blocks"
    review_dir = workspace / "review"
    exports_dir = workspace / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    block_ids = sorted(p.stem for p in blocks_dir.glob("block_*.json"))
    if not block_ids:
        raise ExportValidationError(f"No blocks found in {blocks_dir}.")

    missing_blocks: list[str] = []
    reviewed_texts: list[tuple[str, str]] = []
    unresolved_all: list[dict[str, Any]] = []

    for block_id in block_ids:
        final_path = review_dir / f"{block_id}_final.md"
        if not final_path.exists() or final_path.stat().st_size == 0:
            missing_blocks.append(block_id)
            continue
        content = final_path.read_text(encoding="utf-8").replace("\r\n", "\n").strip()
        if not content:
            missing_blocks.append(block_id)
            continue
        reviewed_texts.append((block_id, content))
        for item in scan_unresolved_markers(content):
            unresolved_all.append({"block_id": block_id, **item})

    if missing_blocks:
        raise ExportValidationError(
            "Missing or empty reviewed files in review/: "
            + ", ".join(f"{b}_final.md" for b in missing_blocks)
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

    manifest = load_manifest(workspace)
    sec_info = (
        f"{cfg.asr.secondary.model} ({cfg.asr.secondary.backend})"
        if manifest.stages.get("asr_merged", {}).get("dual_enabled")
        else "disabled"
    )
    archive_header = (
        "---\n"
        f'title: "{cfg.project.name}"\n'
        f"exported_at: {utc_now_iso()}\n"
        f"source_file: {manifest.source_file}\n"
        f"source_sha256: {manifest.source_sha256}\n"
        f"asr_primary: {cfg.asr.primary.model}\n"
        f"asr_secondary: {sec_info}\n"
        f"llm_model: {cfg.llm.model}\n"
        f"block_count: {len(reviewed_texts)}\n"
        f"unresolved_markers: {len(unresolved_all)}\n"
        "---\n\n"
    )
    archive_body = "\n\n".join(
        f"## {block_id}\n\n{_visible_anchors_for_archive(txt)}"
        for block_id, txt in reviewed_texts
    )
    archive_path = exports_dir / "livshistorie_arkiv.md"
    atomic_write_text(archive_path, f"{archive_header}# {cfg.project.name} (Arkivudgave)\n\n{archive_body}\n")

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
