"""Stage 4: Offline static HTML side-by-side review generator with validated audio jumps."""

from __future__ import annotations

import html
import re
from pathlib import Path

from .config import update_manifest
from .models import Block, Manifest, PipelineConfig, QAReport
from .utils import atomic_write_text, format_timestamp_mmss, parse_timestamp_to_seconds, sha256_text

_CSP_META = (
    '<meta http-equiv="Content-Security-Policy" '
    "content=\"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self';\">"
)


def _render_polished_html(polished_md: str, block: Block) -> str:
    """Escape Markdown text and render validated <!-- MM:SS --> anchors + [?] badges."""
    escaped = html.escape(polished_md)
    min_sec = max(0, block.start_ms // 1000)
    max_sec = (block.end_ms // 1000) + 1

    def _anchor_btn(match: re.Match[str]) -> str:
        ts = match.group(1)
        secs = parse_timestamp_to_seconds(ts)
        if min_sec <= secs <= max_sec:
            return (
                f'<button class="ts-btn" type="button" onclick="seekAudio({secs})">'
                f"&#9654; {ts}</button>"
            )
        return f'<span class="badge warn" title="Uden for blokkens tidsinterval">⚠ {ts}</span>'

    escaped = re.sub(r"&lt;!--\s*((?:\d+:)?\d{2}:\d{2})\s*--&gt;", _anchor_btn, escaped)
    escaped = escaped.replace("[?]", '<mark class="uncertain">[?]</mark>')
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", escaped) if p.strip()]
    return "\n".join(f"<p>{p.replace(chr(10), '<br>')}</p>" for p in paragraphs)


def _render_raw_html(block: Block, disagreement_threshold: float) -> str:
    rows: list[str] = []
    for u in block.utterances:
        ts = format_timestamp_mmss(u.start_ms)
        secs = max(0, u.start_ms // 1000)
        spk = f'<span class="spk">{html.escape(u.speaker)}:</span> ' if u.speaker else ""
        warn_badges = "".join(
            f' <span class="badge warn">{html.escape(w)}</span>' for w in u.warnings
        )
        alt_html = ""
        if (
            u.secondary_text
            and u.agreement_score is not None
            and u.agreement_score < disagreement_threshold
        ):
            alt_html = (
                f'<div class="alt-asr">'
                f"<strong>ALT ({u.agreement_score:.2f}):</strong> "
                f"{html.escape(u.secondary_text)}"
                f"</div>"
            )
        rows.append(
            f'<div class="utt">'
            f'<button class="ts-btn" type="button" onclick="seekAudio({secs})">'
            f"&#9654; {ts}</button> "
            f"{spk}{html.escape(u.text)}{warn_badges}{alt_html}"
            f"</div>"
        )
    return "\n".join(rows)


def _render_raw_clean_text(block: Block) -> str:
    """Create timestamp-stripped text for optional meld/VS Code diff comparison."""
    lines: list[str] = []
    for u in block.utterances:
        spk = f"{u.speaker}: " if u.speaker else ""
        lines.append(f"{spk}{u.text.strip()}")
    return "\n\n".join(lines) + "\n"


def _build_review_html(
    block: Block,
    polished_md: str,
    qa: QAReport,
    disagreement_threshold: float,
    project_name: str,
) -> str:
    qa_class = "ok" if qa.passed else "flagged"
    flags_str = ", ".join(qa.flags) if qa.flags else "ingen"
    years_str = f" | Manglende årstal: {', '.join(qa.missing_years)}" if qa.missing_years else ""
    qa_summary = (
        f"<strong>QA:</strong> {'OK' if qa.passed else 'TJEK'}"
        f" &middot; Ordratio: {qa.word_ratio:.2f} ({qa.polished_words}/{qa.raw_words})"
        f" &middot; [?]: {qa.uncertainty_count}"
        f" &middot; Flags: {html.escape(flags_str)}{html.escape(years_str)}"
    )

    disagreements = sum(
        1
        for u in block.utterances
        if u.agreement_score is not None and u.agreement_score < disagreement_threshold
    )

    raw_html = _render_raw_html(block, disagreement_threshold)
    pol_html = _render_polished_html(polished_md, block)
    title = f"{project_name} – {block.block_id} ({format_timestamp_mmss(block.start_ms)}–{format_timestamp_mmss(block.end_ms)})"

    return f"""<!DOCTYPE html>
<html lang="da">
<head>
<meta charset="utf-8">
{_CSP_META}
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #f6f7f9;
    --panel: #ffffff;
    --text: #1c2430;
    --muted: #5a6577;
    --border: #d8dee6;
    --accent: #1d5bd6;
    --ok-bg: #e7f6ec;
    --ok-border: #2e8b57;
    --warn-bg: #fff3e0;
    --warn-border: #d97706;
    --alt-bg: #eef2ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
  }}
  header {{
    position: sticky;
    top: 0;
    z-index: 10;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    padding: 0.75rem 1.25rem;
  }}
  h1 {{ margin: 0 0 0.4rem 0; font-size: 1.05rem; }}
  .qa-banner {{
    padding: 0.45rem 0.75rem;
    border-radius: 6px;
    font-size: 0.9rem;
    margin-bottom: 0.5rem;
    border-left: 4px solid;
  }}
  .qa-banner.ok {{ background: var(--ok-bg); border-color: var(--ok-border); }}
  .qa-banner.flagged {{ background: var(--warn-bg); border-color: var(--warn-border); }}
  audio {{ width: 100%; height: 36px; }}
  .hint {{ font-size: 0.82rem; color: var(--muted); margin-top: 0.25rem; }}
  main {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
    padding: 1rem 1.25rem 2rem;
  }}
  @media (max-width: 900px) {{ main {{ grid-template-columns: 1fr; }} }}
  section {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem 1.15rem;
  }}
  h2 {{
    margin: 0 0 0.75rem 0;
    font-size: 0.95rem;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    padding-bottom: 0.4rem;
  }}
  .utt {{
    margin-bottom: 0.65rem;
    padding-bottom: 0.55rem;
    border-bottom: 1px dashed #e5e9f0;
    font-size: 0.92rem;
  }}
  .spk {{ font-weight: 600; color: #0f3a8a; }}
  .ts-btn {{
    display: inline-block;
    border: 1px solid var(--accent);
    background: #eff4ff;
    color: var(--accent);
    border-radius: 4px;
    padding: 0.08rem 0.4rem;
    font-size: 0.78rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    cursor: pointer;
    margin-right: 0.3rem;
  }}
  .ts-btn:hover {{ background: var(--accent); color: #fff; }}
  .alt-asr {{
    margin-top: 0.3rem;
    padding: 0.3rem 0.5rem;
    background: var(--alt-bg);
    border-left: 3px solid var(--accent);
    font-size: 0.85rem;
    border-radius: 3px;
  }}
  mark.uncertain {{
    background: #fde047;
    color: #111;
    font-weight: 700;
    padding: 0 0.2rem;
    border-radius: 3px;
  }}
  .badge.warn {{
    background: #fee2e2;
    color: #991b1b;
    font-size: 0.72rem;
    padding: 0.08rem 0.35rem;
    border-radius: 4px;
    font-weight: 600;
  }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <div class="qa-banner {qa_class}">{qa_summary} &middot; Dual-ASR uenigheder: {disagreements}</div>
  <audio id="player" controls preload="metadata" src="../audio/master_16k.wav"></audio>
  <div class="hint">Klik på et tidsstempel for at hoppe til <code>t - 1.5s</code> og afspille. Redigér <code>review/{html.escape(block.block_id)}_final.md</code> i VS Code.</div>
</header>
<main>
  <section>
    <h2>Rå ASR ({len(block.utterances)} ytringer)</h2>
    {raw_html}
  </section>
  <section>
    <h2>Poleret dansk (udkast)</h2>
    {pol_html}
  </section>
</main>
<script>
  function seekAudio(seconds) {{
    const player = document.getElementById("player");
    const target = Math.max(0, seconds - 1.5);
    player.currentTime = target;
    player.play().catch(() => {{}});
  }}
</script>
</body>
</html>
"""


def generate_review_pack(workspace: Path, cfg: PipelineConfig) -> dict[str, list[Path]]:
    """Seed/refresh untouched review/*_final.md files under manifest lock and build CSP HTML pages."""
    polished_dir = workspace / "polished"
    blocks_dir = workspace / "blocks"
    review_dir = workspace / "review"
    work_dir = workspace / "work"
    review_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    pol_files = sorted(polished_dir.glob("block_*.md"))
    if not pol_files:
        raise FileNotFoundError(
            f"No polished Markdown files in {polished_dir}. Run `interview-pipe polish` first."
        )

    initialized_finals: list[Path] = []
    refreshed_finals: list[Path] = []
    html_pages: list[Path] = []

    for pol_path in pol_files:
        block_id = pol_path.stem
        blk_path = blocks_dir / f"{block_id}.json"
        if not blk_path.exists():
            continue
        block = Block.model_validate_json(blk_path.read_text(encoding="utf-8"))
        polished_md = pol_path.read_text(encoding="utf-8")
        polished_sha = sha256_text(polished_md)

        qa_path = polished_dir / f"{block_id}.qa.json"
        if not qa_path.exists():
            raise RuntimeError(
                f"Missing QA report {qa_path} for {block_id}. "
                f"Re-run `interview-pipe polish --block {block_id}` first."
            )
        qa = QAReport.model_validate_json(qa_path.read_text(encoding="utf-8"))
        if (
            block.content_hash
            and qa.block_content_hash
            and qa.block_content_hash != block.content_hash
        ):
            raise RuntimeError(
                f"Polished draft/QA for {block_id} is stale relative to {blk_path}. "
                f"Run `interview-pipe polish --block {block_id}` first."
            )
        if qa.draft_sha256 != polished_sha:
            raise RuntimeError(
                f"Polished draft {pol_path} does not match QA report draft_sha256. "
                f"Re-run `interview-pipe polish --block {block_id}` before building the review pack."
            )

        final_md = review_dir / f"{block_id}_final.md"

        def _seed_or_refresh(
            m: Manifest,
            bid: str = block_id,
            bhash: str = block.content_hash,
            f_path: Path = final_md,
            p_md: str = polished_md,
            p_sha: str = polished_sha,
            q_rep: QAReport = qa,
        ) -> None:
            seed_info = m.review_seeds.get(bid, {})
            is_approved = bid in m.approved_blocks and (
                not bhash or m.approved_blocks[bid] == bhash
            )
            provenance = {
                "seed_sha256": p_sha,
                "block_content_hash": bhash,
                "llm_model": q_rep.model,
                "asr_primary_models": q_rep.asr_primary_models,
                "asr_secondary_models": q_rep.asr_secondary_models,
            }
            if not f_path.exists():
                atomic_write_text(f_path, p_md)
                m.review_seeds[bid] = provenance
                initialized_finals.append(f_path)
            elif not is_approved and seed_info.get("seed_sha256"):
                current_sha = sha256_text(f_path.read_text(encoding="utf-8"))
                if current_sha == seed_info["seed_sha256"] and current_sha != p_sha:
                    atomic_write_text(f_path, p_md)
                    m.review_seeds[bid] = provenance
                    refreshed_finals.append(f_path)

        update_manifest(workspace, _seed_or_refresh)

        raw_clean = work_dir / f"{block_id}_raw_clean.txt"
        atomic_write_text(raw_clean, _render_raw_clean_text(block))

        html_path = review_dir / f"{block_id}_review.html"
        html_doc = _build_review_html(
            block=block,
            polished_md=polished_md,
            qa=qa,
            disagreement_threshold=cfg.asr.secondary.disagreement_threshold,
            project_name=cfg.project.name,
        )
        atomic_write_text(html_path, html_doc)
        html_pages.append(html_path)

    return {
        "initialized_finals": initialized_finals,
        "refreshed_finals": refreshed_finals,
        "html_pages": html_pages,
    }
