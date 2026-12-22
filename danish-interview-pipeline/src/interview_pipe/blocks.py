"""Pause-aware semantic block builder with content-hash integrity protection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import load_manifest, update_manifest
from .models import Block, BlocksConfig, PipelineConfig, Utterance
from .utils import (
    atomic_write_json,
    count_words,
    format_timestamp_mmss,
    read_jsonl_resumable,
    sha256_file,
    sha256_text,
)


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


def compute_block_content_hash(utterances: list[Utterance]) -> str:
    """Compute a deterministic hash representing a block's exact utterances and provenance."""
    payload = [
        {
            "utt_id": u.utt_id,
            "start_ms": u.start_ms,
            "end_ms": u.end_ms,
            "audio_channel": u.audio_channel,
            "speaker": u.speaker,
            "text": u.text,
            "model": u.model,
            "model_revision": u.model_revision,
            "secondary_text": u.secondary_text,
            "secondary_model": u.secondary_model,
            "secondary_backend": u.secondary_backend,
            "agreement_score": u.agreement_score,
        }
        for u in utterances
    ]
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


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
            if u_words > cfg.hard_max_words:
                raise ValueError(
                    f"Utterance {utterances[end].utt_id} has {u_words} words, exceeding "
                    f"blocks.hard_max_words={cfg.hard_max_words}. Inspect for an ASR hallucination "
                    "or increase blocks.hard_max_words."
                )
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
                start_ms=min(u.start_ms for u in chunk),
                end_ms=max(u.end_ms for u in chunk),
                word_count=sum(count_words(u.text) for u in chunk),
                content_hash=compute_block_content_hash(chunk),
                utterances=chunk,
                prev_context_raw=prev_ctx,
            )
        )
        cursor = cut
        block_idx += 1

    return blocks


def write_blocks_from_workspace(
    workspace: Path,
    cfg: PipelineConfig,
    force_rebuild: bool = False,
) -> list[Block]:
    """Read current ASR utterances, guard reviewed artifacts on rebuild, and write blocks."""
    manifest = load_manifest(workspace)
    edda_path = workspace / "asr" / "edda_utterances.jsonl"
    merged_path = workspace / "asr" / "merged_utterances.jsonl"

    merged_meta = manifest.stages.get("asr_merged", {})
    edda_sha = sha256_file(edda_path) if edda_path.exists() else ""

    if merged_path.exists() and merged_meta.get("edda_sha256") in ("", edda_sha):
        asr_path = merged_path
    elif edda_path.exists():
        asr_path = edda_path
    elif merged_path.exists():
        asr_path = merged_path
    else:
        raise FileNotFoundError(
            f"No ASR utterances found in {workspace / 'asr'}. Run `interview-pipe transcribe` first."
        )

    utterances = [Utterance.model_validate(r) for r in read_jsonl_resumable(asr_path)[0]]
    blocks = build_semantic_blocks(utterances, cfg.blocks)
    new_hashes = {b.block_id: b.content_hash for b in blocks}

    old_hashes = manifest.stages.get("blocks", {}).get("block_hashes", {})
    review_dir = workspace / "review"
    has_reviewed_files = review_dir.exists() and any(review_dir.glob("block_*_final.md"))
    changed_after_review = (has_reviewed_files or bool(manifest.approved_blocks)) and (
        old_hashes != new_hashes
    )

    if changed_after_review and not force_rebuild:
        raise RuntimeError(
            "Rebuilding blocks would change block boundaries or text after review/approval has begun. "
            "Use a new workspace (recommended for full runs after a pilot), or pass --force-rebuild "
            "to rebuild blocks (existing review/*_final.md files will NOT be deleted, and stale "
            "approvals will be cleared)."
        )

    blocks_dir = workspace / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)
    for old in blocks_dir.glob("block_*.json"):
        old.unlink()
    for blk in blocks:
        atomic_write_json(blocks_dir / f"{blk.block_id}.json", blk.model_dump())

    def _record(m: Any) -> None:
        m.stages["blocks"] = {
            "block_count": len(blocks),
            "block_ids": [b.block_id for b in blocks],
            "block_hashes": new_hashes,
            "total_words": sum(b.word_count for b in blocks),
            "asr_source": str(asr_path.relative_to(workspace)),
        }
        m.approved_blocks = {
            bid: h
            for bid, h in m.approved_blocks.items()
            if h and new_hashes.get(bid) == h
        }

    update_manifest(workspace, _record)
    return blocks
