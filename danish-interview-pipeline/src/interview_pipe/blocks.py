"""Pause-aware semantic block builder for Stage 3 LLM editing."""

from __future__ import annotations

from pathlib import Path

from .config import load_manifest, save_manifest
from .models import Block, BlocksConfig, PipelineConfig, Utterance
from .utils import atomic_write_json, count_words, format_timestamp_mmss, read_jsonl


def _split_score(prev_u: Utterance, next_u: Utterance, preferred_pause_ms: int) -> int:
    """Higher score = better natural boundary between prev_u and next_u."""
    score = 0
    if next_u.gap_before_ms >= preferred_pause_ms:
        score += 4
    elif next_u.gap_before_ms >= 800:
        score += 2
    if prev_u.speaker != next_u.speaker:
        score += 3
    stripped = prev_u.text.strip()
    if stripped and stripped[-1] in ".?!":
        score += 2
    return score


def _format_prev_context(utterances: list[Utterance], count: int) -> str:
    tail = utterances[-count:] if count > 0 else []
    lines: list[str] = []
    for u in tail:
        spk = f"{u.speaker}: " if u.speaker else ""
        ts = format_timestamp_mmss(u.start_ms)
        lines.append(f"[{ts}] {spk}{u.text.strip()}")
    return "\n".join(lines)


def build_semantic_blocks(utterances: list[Utterance], cfg: BlocksConfig) -> list[Block]:
    """Group consecutive utterances into ~3-4 min editing blocks aligned to natural pauses."""
    if not utterances:
        return []

    blocks: list[Block] = []
    cursor = 0
    n = len(utterances)
    block_idx = 0

    while cursor < n:
        words_so_far = 0
        best_end: int | None = None
        best_score = -1
        best_distance = 10**9
        end = cursor

        while end < n:
            u_words = max(1, count_words(utterances[end].text))
            if words_so_far > 0 and words_so_far + u_words > cfg.hard_max_words:
                break
            words_so_far += u_words
            end += 1

            if end == n:
                best_end = n
                break

            if words_so_far >= cfg.target_min_words:
                sc = _split_score(utterances[end - 1], utterances[end], cfg.preferred_pause_ms)
                dist = abs(words_so_far - cfg.target_max_words)
                # Prefer higher pause/speaker score; break ties closer to target_max_words
                if sc > best_score or (sc == best_score and dist < best_distance):
                    best_score = sc
                    best_distance = dist
                    best_end = end

        cut = best_end if best_end is not None else max(cursor + 1, end)
        chunk = utterances[cursor:cut]
        prev_ctx = (
            _format_prev_context(blocks[-1].utterances, cfg.prev_context_utterances)
            if blocks
            else ""
        )
        blocks.append(
            Block(
                block_id=f"block_{block_idx:03d}",
                index=block_idx,
                start_ms=chunk[0].start_ms,
                end_ms=chunk[-1].end_ms,
                word_count=sum(count_words(u.text) for u in chunk),
                utterances=chunk,
                prev_context_raw=prev_ctx,
            )
        )
        cursor = cut
        block_idx += 1

    return blocks


def write_blocks_from_workspace(workspace: Path, cfg: PipelineConfig) -> list[Block]:
    """Read merged (or edda) ASR utterances and write blocks/block_NNN.json."""
    asr_path = workspace / "asr" / "merged_utterances.jsonl"
    if not asr_path.exists():
        asr_path = workspace / "asr" / "edda_utterances.jsonl"
    if not asr_path.exists():
        raise FileNotFoundError(
            f"No ASR utterances found in {workspace / 'asr'}. Run `interview-pipe transcribe` first."
        )

    utterances = [Utterance.model_validate(r) for r in read_jsonl(asr_path)]
    blocks = build_semantic_blocks(utterances, cfg.blocks)
    blocks_dir = workspace / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    for old in blocks_dir.glob("block_*.json"):
        old.unlink()
    for blk in blocks:
        atomic_write_json(blocks_dir / f"{blk.block_id}.json", blk.model_dump())

    manifest = load_manifest(workspace)
    manifest.stages["blocks"] = {
        "block_count": len(blocks),
        "total_words": sum(b.word_count for b in blocks),
    }
    save_manifest(workspace, manifest)
    return blocks
