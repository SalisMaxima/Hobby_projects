"""Shared file, hashing, timestamp, and repetition-detection helpers."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically using a unique temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding=encoding,
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_name = f.name
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if tmp_name and os.path.exists(tmp_name):
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
        raise


def atomic_write_json(path: Path, data: Any) -> None:
    """Serialize JSON with UTF-8 preservation and atomic replacement."""
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append a single JSON object line with flush and fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read all non-empty JSON lines from a JSONL file."""
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    return items


def read_jsonl_resumable(path: Path) -> tuple[list[dict[str, Any]], bool]:
    """Read JSONL rows from binary lines, recovering from a torn final row or missing newline.

    - Handles UTF-8 multibyte truncation (e.g., Danish å/ø/æ) in the final row.
    - Normalizes a missing terminal newline even when the final JSON object parses cleanly.
    - Raises ValueError on any corruption before the final non-empty row.
    Returns (valid_items, rewrote_file).
    """
    if not path.exists():
        return [], False

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return [], False

    missing_trailing_newline = not raw_bytes.endswith(b"\n")
    raw_lines: list[tuple[int, bytes]] = []
    for line_no, raw_line in enumerate(raw_bytes.splitlines(), start=1):
        stripped = raw_line.strip()
        if stripped:
            raw_lines.append((line_no, stripped))

    if not raw_lines:
        return [], False

    items: list[dict[str, Any]] = []
    recovered = False
    last_idx = len(raw_lines) - 1
    for idx, (line_no, line_bytes) in enumerate(raw_lines):
        try:
            text = line_bytes.decode("utf-8")
            obj = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if idx == last_idx:
                recovered = True
                break
            raise ValueError(f"Corrupt JSONL line {line_no} in {path}: {exc}") from exc
        if not isinstance(obj, dict):
            if idx == last_idx:
                recovered = True
                break
            raise ValueError(f"Expected JSON object on line {line_no} in {path}")
        items.append(obj)

    rewrote = recovered or (bool(items) and missing_trailing_newline)
    if rewrote:
        write_jsonl_atomic(path, items)
    return items, rewrote


def write_jsonl_atomic(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically write an entire JSONL file."""
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    atomic_write_text(path, content)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def format_timestamp_mmss(ms: int) -> str:
    """Format milliseconds as MM:SS (or H:MM:SS when >= 1 hour)."""
    total_seconds = max(0, int(ms // 1000))
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def parse_timestamp_to_seconds(ts: str) -> int:
    """Parse MM:SS or H:MM:SS into integer seconds."""
    parts = [int(p) for p in ts.strip().split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    raise ValueError(f"Invalid timestamp format: {ts!r}")


def tokenize_normalized(text: str) -> list[str]:
    """Lowercase Unicode word tokenization (preserves æ/ø/å)."""
    return [m.group(0).lower() for m in _WORD_RE.finditer(text)]


def count_words(text: str) -> int:
    """Count words while ignoring HTML comment timestamp anchors."""
    without_comments = re.sub(r"<!--.*?-->", " ", text, flags=re.DOTALL)
    return len(_WORD_RE.findall(without_comments))


def detect_repetition_loop(
    text: str,
    min_ngram: int = 3,
    max_ngram: int = 8,
    min_repeats: int = 3,
) -> str | None:
    """Detect consecutive repeated n-grams typical of Whisper/LLM looping.

    Returns the repeated phrase if found, otherwise None.
    """
    tokens = tokenize_normalized(text)
    n_tokens = len(tokens)
    if n_tokens < min_ngram * min_repeats:
        return None

    for n in range(min_ngram, min(max_ngram, n_tokens // min_repeats) + 1):
        limit = n_tokens - n * min_repeats + 1
        for i in range(limit):
            phrase = tokens[i : i + n]
            repeats = 1
            while i + (repeats + 1) * n <= n_tokens:
                nxt = tokens[i + repeats * n : i + (repeats + 1) * n]
                if nxt == phrase:
                    repeats += 1
                else:
                    break
            if repeats >= min_repeats:
                return " ".join(phrase)
    return None
