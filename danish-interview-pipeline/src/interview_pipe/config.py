"""Configuration, manifest management, and workspace initialization."""

from __future__ import annotations

from pathlib import Path

import yaml

from .models import Manifest, PipelineConfig, utc_now_iso
from .utils import atomic_write_json, atomic_write_text

PACKAGE_ROOT = Path(__file__).resolve().parents[2]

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

WORKSPACE_GITIGNORE = """\
# Private interview recordings and transcripts – never commit!
audio/
work/
asr/
blocks/
polished/
review/
exports/
manifest.json
config.yaml
prompts/glossary.yaml
prompts/few_shot.yaml
*.wav
*.mp3
*.m4a
*.flac
*.ogg
*.opus
*.gguf
"""


def _read_template(relative_path: str, fallback: str) -> str:
    candidate = PACKAGE_ROOT / relative_path
    if candidate.exists():
        return candidate.read_text(encoding="utf-8")
    return fallback


def load_config(workspace: Path) -> PipelineConfig:
    """Load config.yaml from workspace, returning defaults if absent."""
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
    """Persist manifest.json atomically with updated timestamp."""
    manifest.updated_at = utc_now_iso()
    manifest_path = workspace / "manifest.json"
    atomic_write_json(manifest_path, manifest.model_dump())
    return manifest_path


def init_workspace(target_dir: Path) -> list[Path]:
    """Scaffold an interview workspace without overwriting existing user files."""
    target_dir = target_dir.expanduser().resolve()
    created: list[Path] = []

    for rel in WORKSPACE_DIRS:
        d = target_dir / rel
        d.mkdir(parents=True, exist_ok=True)

    templates: dict[str, str] = {
        ".gitignore": WORKSPACE_GITIGNORE,
        "config.yaml": _read_template(
            "config.example.yaml",
            yaml.safe_dump(PipelineConfig().model_dump(), sort_keys=False, allow_unicode=True),
        ),
        "prompts/system_danish.txt": _read_template(
            "prompts/system_danish.txt",
            "Du er en nænsom dansk redaktør.\n",
        ),
        "prompts/glossary.yaml": _read_template(
            "prompts/glossary.example.yaml",
            "entries: []\n",
        ),
        "prompts/few_shot.yaml": _read_template(
            "prompts/few_shot.example.yaml",
            "examples: []\n",
        ),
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
