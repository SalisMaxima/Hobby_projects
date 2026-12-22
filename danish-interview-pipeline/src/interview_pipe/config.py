"""Configuration, locked manifest management, and packaged workspace initialization."""

from __future__ import annotations

import fcntl
import importlib.resources
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import yaml

from .models import Manifest, PipelineConfig, utc_now_iso
from .utils import atomic_write_json, atomic_write_text

WORKSPACE_DIRS = (
    "prompts",
    "audio/original",
    "work",
    "asr",
    "blocks",
    "polished",
    "review",
    "exports",
)

REQUIRED_GITIGNORE_RULES: tuple[str, ...] = (
    "audio/",
    "work/",
    "asr/",
    "blocks/",
    "polished/",
    "review/",
    "exports/",
    "manifest.json",
    ".manifest.lock",
    "config.yaml",
    "prompts/glossary.yaml",
    "prompts/few_shot.yaml",
    "*.wav",
    "*.mp3",
    "*.m4a",
    "*.flac",
    "*.ogg",
    "*.opus",
    "*.gguf",
)

WORKSPACE_GITIGNORE = (
    "# Private interview recordings and transcripts – never commit!\n"
    + "\n".join(REQUIRED_GITIGNORE_RULES)
    + "\n"
)


def _read_template(filename: str) -> str:
    """Load a shipped template from package resources (works for wheel & editable installs)."""
    resource = importlib.resources.files("interview_pipe.templates").joinpath(filename)
    return resource.read_text(encoding="utf-8")


@contextmanager
def _manifest_lock(workspace: Path) -> Iterator[None]:
    workspace.mkdir(parents=True, exist_ok=True)
    lock_path = workspace / ".manifest.lock"
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _ensure_gitignore_rules(gitignore_path: Path) -> bool:
    """Create .gitignore or append any missing private-data rules while preserving existing lines."""
    if not gitignore_path.exists():
        atomic_write_text(gitignore_path, WORKSPACE_GITIGNORE)
        return True

    existing_text = gitignore_path.read_text(encoding="utf-8")
    existing_rules = {
        line.strip()
        for line in existing_text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    missing = [rule for rule in REQUIRED_GITIGNORE_RULES if rule not in existing_rules]
    if not missing:
        return False

    separator = "" if (not existing_text or existing_text.endswith("\n")) else "\n"
    addition = (
        f"{separator}\n# Added by interview-pipe (private interview data)\n"
        + "\n".join(missing)
        + "\n"
    )
    atomic_write_text(gitignore_path, existing_text + addition)
    return True


def load_config(workspace: Path) -> PipelineConfig:
    """Load config.yaml from workspace."""
    cfg_path = workspace / "config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Missing {cfg_path}. Run `interview-pipe init {workspace}` first."
        )
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return PipelineConfig.model_validate(raw)


def load_manifest(workspace: Path) -> Manifest:
    """Load manifest.json from workspace, or return a fresh Manifest."""
    manifest_path = workspace / "manifest.json"
    if not manifest_path.exists():
        return Manifest()
    return Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))


def save_manifest(workspace: Path, manifest: Manifest) -> Path:
    """Persist manifest.json atomically under an exclusive file lock."""
    with _manifest_lock(workspace):
        manifest.updated_at = utc_now_iso()
        manifest_path = workspace / "manifest.json"
        atomic_write_json(manifest_path, manifest.model_dump())
        return manifest_path


def update_manifest(workspace: Path, mutator: Callable[[Manifest], None]) -> Manifest:
    """Lock, load, mutate, and atomically persist manifest.json to prevent lost updates."""
    with _manifest_lock(workspace):
        manifest = load_manifest(workspace)
        mutator(manifest)
        manifest.updated_at = utc_now_iso()
        atomic_write_json(workspace / "manifest.json", manifest.model_dump())
        return manifest


def init_workspace(target_dir: Path) -> list[Path]:
    """Scaffold an interview workspace and ensure private-data .gitignore rules exist."""
    target_dir = target_dir.expanduser().resolve()
    created: list[Path] = []

    for rel in WORKSPACE_DIRS:
        (target_dir / rel).mkdir(parents=True, exist_ok=True)

    gitignore_path = target_dir / ".gitignore"
    if _ensure_gitignore_rules(gitignore_path):
        created.append(gitignore_path)

    templates: dict[str, str] = {
        "config.yaml": _read_template("config.example.yaml"),
        "prompts/system_danish.txt": _read_template("system_danish.txt"),
        "prompts/glossary.yaml": _read_template("glossary.example.yaml"),
        "prompts/few_shot.yaml": _read_template("few_shot.example.yaml"),
    }

    for rel_path, content in templates.items():
        dest = target_dir / rel_path
        if not dest.exists():
            atomic_write_text(dest, content)
            created.append(dest)

    manifest_path = target_dir / "manifest.json"
    if not manifest_path.exists():
        save_manifest(target_dir, Manifest())
        created.append(manifest_path)

    return created
