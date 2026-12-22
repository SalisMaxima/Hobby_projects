"""Typer CLI entrypoint (`interview-pipe`) covering Stages 0 through 5."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from .asr_edda import transcribe_utterances_edda
from .asr_pianissimo import run_secondary_asr_and_merge
from .audio import run_preprocess
from .blocks import write_blocks_from_workspace
from .config import init_workspace, load_config, load_manifest, update_manifest
from .diarize import preview_speakers as compute_speaker_preview
from .diarize import run_diarization
from .export import ExportValidationError, run_export
from .models import Block, Manifest, QAReport
from .polish import (
    compute_block_effective_request_hash,
    compute_prompt_hash,
    load_few_shot,
    load_glossary,
    load_system_prompt,
    run_polish,
)
from .preflight import PreflightError, run_preflight
from .review import generate_review_pack

app = typer.Typer(
    name="interview-pipe",
    help="100% local Danish life-story interview transcription and LLM polishing pipeline.",
    no_args_is_help=True,
)
console = Console()


def _resolve_ws(workspace: Path | None) -> Path:
    return (workspace or Path.cwd()).expanduser().resolve()


@app.command()
def init(
    target_dir: Path = typer.Argument(..., help="Directory for the private interview workspace."),
) -> None:
    """Scaffold workspace folders, .gitignore (preserving existing rules), config, and prompts."""
    created = init_workspace(target_dir)
    console.print(f"[green]Initialized workspace:[/green] {target_dir.expanduser().resolve()}")
    if created:
        console.print(f"Created/updated {len(created)} file(s).")
    else:
        console.print("All template files and .gitignore rules already existed (left untouched).")


@app.command()
def preflight(
    stage: Literal["asr", "polish"] = typer.Option(
        ..., "--stage", help="Stage to validate: 'asr' or 'polish'."
    ),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Validate ffmpeg, source SHA-256, GPU VRAM headroom (and Ollama unload), or loopback LLM."""
    ws = _resolve_ws(workspace)
    cfg = load_config(ws)
    try:
        report = run_preflight(ws, cfg, stage=stage)
    except PreflightError as exc:
        console.print(f"[red]Preflight failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Preflight OK[/green] (stage={report['stage']})")
    console.print(f"  source SHA-256: {report['source_sha256'][:16]}...")
    if report.get("ollama_unloaded"):
        console.print(f"  unloaded Ollama models: {', '.join(report['ollama_unloaded'])}")
    if report.get("gpus"):
        gpu = report["gpus"][0]
        console.print(f"  GPU: {gpu['name']} ({gpu['free_mib']} / {gpu['total_mib']} MiB free)")
    if report.get("model_warning"):
        console.print(f"[yellow]Warning:[/yellow] {report['model_warning']}")


@app.command()
def preprocess(
    pilot_seconds: int | None = typer.Option(
        None, "--pilot-seconds", help="Process only the first N seconds (use a separate pilot workspace)."
    ),
    force_reprocess: bool = typer.Option(
        False,
        "--force-reprocess",
        help="Allow replacing audio after review has begun (invalidates dependent stages & approvals).",
    ),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Verify source SHA-256, stage normalized audio (16 kHz mono), and run Silero VAD."""
    ws = _resolve_ws(workspace)
    cfg = load_config(ws)
    utts = run_preprocess(ws, cfg, pilot_seconds=pilot_seconds, force_reprocess=force_reprocess)
    forced = sum(1 for u in utts if u.forced_split)
    console.print(
        f"[green]Preprocess complete:[/green] {len(utts)} VAD utterances "
        f"(forced splits: {forced}) -> work/vad_utterances.jsonl"
    )


@app.command()
def diarize(
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Run optional pyannote 3.x speaker diarization and align contiguously with VAD utterances."""
    ws = _resolve_ws(workspace)
    cfg = load_config(ws)
    utts = run_diarization(ws, cfg)
    speakers = sorted({u.speaker or "UNKNOWN" for u in utts})
    console.print(
        f"[green]Diarization complete:[/green] {len(utts)} utterances, speakers={speakers}"
    )


@app.command("preview-speakers")
def preview_speakers_cmd(
    samples: int = typer.Option(3, "--samples", help="Sample utterances per speaker."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Show sample timestamps per speaker to help assign speaker_map in config.yaml."""
    ws = _resolve_ws(workspace)
    preview = compute_speaker_preview(ws, samples_per_speaker=samples)
    for spk, items in preview.items():
        console.print(f"\n[bold]{spk}[/bold]")
        for item in items:
            snippet = f" — {item['text']}" if item["text"] else ""
            console.print(
                f"  {item['utt_id']} [{item['start']} -> {item['end']}] ({item['duration_s']}s){snippet}"
            )


@app.command()
def transcribe(
    dual: bool = typer.Option(
        False, "--dual", help="Also run KlangAI/pianissimo-da secondary ASR and score disagreements."
    ),
    force_rebuild: bool = typer.Option(
        False,
        "--force-rebuild",
        help="Allow rebuilding semantic blocks even if review has started (clears stale approvals).",
    ),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Transcribe utterances with pinned edda-v0.2-duo (+ optional dual-ASR) and build blocks."""
    ws = _resolve_ws(workspace)
    cfg = load_config(ws)
    primary = transcribe_utterances_edda(ws, cfg)
    merged = run_secondary_asr_and_merge(ws, cfg, enable_dual=dual)
    blocks = write_blocks_from_workspace(ws, cfg, force_rebuild=force_rebuild)
    warns = sum(1 for u in primary if "repetition_detected" in u.warnings)
    console.print(
        f"[green]Transcribe complete:[/green] {len(merged)} utterances, "
        f"{len(blocks)} semantic blocks (repetition warnings: {warns})."
    )


@app.command()
def polish(
    repolish_stale: bool = typer.Option(
        False,
        "--repolish-stale",
        help="Re-polish unedited/unapproved blocks whose effective request hash changed.",
    ),
    block: str | None = typer.Option(
        None, "--block", help="Explicitly re-polish a single block ID (e.g., block_003 or 003)."
    ),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Polish semantic blocks using local munin-qwen3.5-9B and run QA guardrails."""
    ws = _resolve_ws(workspace)
    cfg = load_config(ws)
    reports = run_polish(ws, cfg, repolish_stale=repolish_stale, target_block=block)
    flagged = [r.block_id for r in reports if not r.passed]
    console.print(
        f"[green]Polish complete:[/green] {len(reports)} block(s) reported, "
        f"{len(flagged)} flagged by QA."
    )
    if flagged:
        console.print(f"[yellow]Flagged blocks:[/yellow] {', '.join(flagged)}")


@app.command("review-pack")
def review_pack(
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Seed/refresh untouched review/*_final.md files and generate offline HTML review pages."""
    ws = _resolve_ws(workspace)
    cfg = load_config(ws)
    result = generate_review_pack(ws, cfg)
    console.print(
        f"[green]Review pack ready:[/green] {len(result['html_pages'])} HTML page(s), "
        f"{len(result['initialized_finals'])} initialized, "
        f"{len(result['refreshed_finals'])} refreshed untouched seed(s)."
    )


@app.command()
def approve(
    block_id: str | None = typer.Argument(None, help="Block ID to approve (e.g., block_000)."),
    all_blocks: bool = typer.Option(
        False, "--all", help="Approve all blocks that have a non-empty review/*_final.md."
    ),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Validate all targets first, then atomically record hash-bound approvals in manifest.json."""
    ws = _resolve_ws(workspace)
    if not block_id and not all_blocks:
        console.print("[red]Specify a block_id or pass --all.[/red]")
        raise typer.Exit(code=1)

    if all_blocks:
        block_ids = sorted(
            p.stem
            for p in (ws / "blocks").glob("block_*.json")
            if (ws / "review" / f"{p.stem}_final.md").exists()
            and (ws / "review" / f"{p.stem}_final.md").stat().st_size > 0
        )
        if not block_ids:
            console.print("[red]No blocks with non-empty review/*_final.md found to approve.[/red]")
            raise typer.Exit(code=1)
    else:
        assert block_id is not None
        block_ids = [block_id]

    # Validate ALL targets before modifying manifest.json
    pending_approvals: dict[str, tuple[str, QAReport | None]] = {}
    for bid in block_ids:
        blk_path = ws / "blocks" / f"{bid}.json"
        final_path = ws / "review" / f"{bid}_final.md"
        if not blk_path.exists():
            console.print(f"[red]Missing {blk_path}.[/red]")
            raise typer.Exit(code=1)
        if not final_path.exists() or final_path.stat().st_size == 0:
            console.print(f"[red]Missing or empty {final_path}.[/red]")
            raise typer.Exit(code=1)
        block = Block.model_validate_json(blk_path.read_text(encoding="utf-8"))
        qa_path = ws / "polished" / f"{bid}.qa.json"
        qa_rep: QAReport | None = None
        if qa_path.exists():
            try:
                qa_rep = QAReport.model_validate_json(qa_path.read_text(encoding="utf-8"))
            except ValueError:
                qa_rep = None
        pending_approvals[bid] = (block.content_hash, qa_rep)

    def _commit_all(m: Manifest) -> None:
        for bid, (bhash, qa_rep) in pending_approvals.items():
            m.approved_blocks[bid] = bhash
            # Preserve generation provenance with the approved final if not already snapshotted
            if bid not in m.review_seeds and qa_rep is not None:
                m.review_seeds[bid] = {
                    "seed_sha256": "",
                    "block_content_hash": bhash,
                    "llm_model": qa_rep.model,
                    "asr_primary_models": qa_rep.asr_primary_models,
                    "asr_secondary_models": qa_rep.asr_secondary_models,
                }

    update_manifest(ws, _commit_all)
    console.print(f"[green]Approved:[/green] {', '.join(pending_approvals)}")


@app.command()
def status(
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Print per-block QA, effective request-hash staleness, [?] count, and approval status."""
    ws = _resolve_ws(workspace)
    cfg = load_config(ws)
    manifest = load_manifest(ws)

    current_prompt_hash = compute_prompt_hash(
        load_system_prompt(ws),
        load_glossary(ws),
        load_few_shot(ws),
        cfg.llm.model,
    )

    block_files = sorted((ws / "blocks").glob("block_*.json"))
    table = Table(title=f"Pipeline Status — {cfg.project.name}")
    table.add_column("Block")
    table.add_column("Polished")
    table.add_column("Stale")
    table.add_column("Ratio", justify="right")
    table.add_column("[?]", justify="right")
    table.add_column("QA Flags")
    table.add_column("Review")

    prev_polished_md = ""
    for bf in block_files:
        bid = bf.stem
        block = Block.model_validate_json(bf.read_text(encoding="utf-8"))
        pol_md = ws / "polished" / f"{bid}.md"
        qa_json = ws / "polished" / f"{bid}.qa.json"
        rev_md = ws / "review" / f"{bid}_final.md"

        _, _, expected_req_hash = compute_block_effective_request_hash(
            block=block,
            prev_polished_md=prev_polished_md,
            prompt_hash=current_prompt_hash,
            cfg=cfg,
        )

        qa: QAReport | None = None
        if qa_json.exists():
            qa = QAReport.model_validate_json(qa_json.read_text(encoding="utf-8"))

        block_mismatch = bool(
            qa and block.content_hash and qa.block_content_hash and qa.block_content_hash != block.content_hash
        )
        is_stale = bool(
            qa and ((qa.request_hash != expected_req_hash) if qa.request_hash else (qa.prompt_hash != current_prompt_hash or block_mismatch))
        )
        ratio_str = f"{qa.word_ratio:.2f}" if qa else "-"
        unc_count = (
            rev_md.read_text(encoding="utf-8").count("[?]")
            if rev_md.exists()
            else (qa.uncertainty_count if qa else 0)
        )
        flags_str = ", ".join(qa.flags) if (qa and qa.flags) else ("ok" if qa else "-")
        if block_mismatch:
            flags_str = f"block_changed, {flags_str}"

        approved_val = manifest.approved_blocks.get(bid)
        if approved_val is not None and (not block.content_hash or approved_val == block.content_hash):
            rev_state = "[green]approved[/green]"
        elif rev_md.exists():
            rev_state = "[cyan]in_review[/cyan]"
        else:
            rev_state = "pending"

        table.add_row(
            bid,
            "yes" if pol_md.exists() else "no",
            "[yellow]yes[/yellow]" if is_stale else "no",
            ratio_str,
            str(unc_count),
            flags_str,
            rev_state,
        )
        if pol_md.exists():
            prev_polished_md = pol_md.read_text(encoding="utf-8")

    console.print(table)


@app.command()
def export(
    allow_unresolved: bool = typer.Option(
        False,
        "--allow-unresolved",
        help="Allow [?] markers in output (does NOT waive missing blocks or approvals).",
    ),
    docx: bool = typer.Option(False, "--docx", help="Also generate DOCX via pandoc."),
    workspace: Path | None = typer.Option(None, "--workspace", "-w", help="Interview workspace dir."),
) -> None:
    """Validate contiguous blocks, approvals, and [?] markers, then assemble final exports."""
    ws = _resolve_ws(workspace)
    cfg = load_config(ws)
    try:
        result = run_export(ws, cfg, allow_unresolved=allow_unresolved, export_docx=docx)
    except ExportValidationError as exc:
        console.print(f"[red]Export blocked:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]Export complete[/green] ({result['blocks']} blocks):")
    console.print(f"  reader:  {result['reader_md']}")
    console.print(f"  archive: {result['archive_md']}")
    if result["docx"]:
        console.print(f"  docx:    {result['docx']}")
    if result["unresolved_count"]:
        console.print(f"[yellow]Warning:[/yellow] {result['unresolved_count']} unresolved [?] marker(s) included.")


if __name__ == "__main__":
    app()
