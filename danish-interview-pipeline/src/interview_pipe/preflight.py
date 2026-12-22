"""Preflight environment, SHA-256 provenance, VRAM, and endpoint checks."""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

from .config import load_manifest, save_manifest
from .models import PipelineConfig
from .utils import sha256_file


class PreflightError(RuntimeError):
    """Raised when a preflight invariant fails."""


def check_binary(name: str) -> str:
    """Verify an external executable exists on PATH and return its resolved path."""
    path = shutil.which(name)
    if not path:
        raise PreflightError(
            f"Required binary '{name}' not found on PATH. "
            f"Install it on Linux Mint with: sudo apt-get install -y {name}"
        )
    return path


def verify_source_audio(workspace: Path, cfg: PipelineConfig) -> tuple[Path, str]:
    """Confirm source audio exists and verify or record its SHA-256 in manifest.json."""
    source_path = Path(cfg.audio.source_file)
    if not source_path.is_absolute():
        source_path = workspace / source_path
    if not source_path.exists():
        raise PreflightError(
            f"Source audio file not found: {source_path}. "
            "Place your recording in audio/original/ or update audio.source_file in config.yaml."
        )

    digest = sha256_file(source_path)
    manifest = load_manifest(workspace)
    if manifest.source_sha256 and manifest.source_sha256 != digest:
        raise PreflightError(
            f"Source audio SHA-256 mismatch for {source_path}!\n"
            f"  manifest: {manifest.source_sha256}\n"
            f"  actual:   {digest}\n"
            "Original recordings must remain immutable. Use a new workspace for a different recording."
        )

    manifest.source_file = str(cfg.audio.source_file)
    manifest.source_sha256 = digest
    save_manifest(workspace, manifest)
    return source_path, digest


def query_gpu_vram_mib() -> list[dict[str, Any]]:
    """Query NVIDIA GPU name, total VRAM, and free VRAM (MiB) via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return []
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return []

    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            try:
                gpus.append(
                    {
                        "name": parts[0],
                        "total_mib": int(float(parts[1])),
                        "free_mib": int(float(parts[2])),
                    }
                )
            except ValueError:
                continue
    return gpus


def unload_ollama_models(ollama_base: str = "http://localhost:11434", timeout_s: int = 10) -> list[str]:
    """Unload any models currently held resident in VRAM by Ollama.

    Returns the list of unloaded model names. Quietly returns [] if Ollama is unreachable.
    """
    base = ollama_base.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/ps", timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return []

    loaded = [m.get("name") for m in data.get("models", []) if m.get("name")]
    unloaded: list[str] = []
    for name in loaded:
        payload = json.dumps({"model": name, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s):
                unloaded.append(name)
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return unloaded


def check_llm_endpoint(cfg: PipelineConfig, timeout_s: int = 10) -> list[str]:
    """Verify the OpenAI-compatible /models endpoint responds and return available IDs."""
    url = f"{cfg.llm.base_url.rstrip('/')}/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise PreflightError(
            f"LLM endpoint unreachable at {url}: {exc}\n"
            "Start llama-server (scripts/start_llama_server.sh) or Ollama before running Stage 3."
        ) from exc

    return [str(m.get("id", "")) for m in data.get("data", []) if m.get("id")]


def run_preflight(
    workspace: Path,
    cfg: PipelineConfig,
    stage: Literal["asr", "polish"],
) -> dict[str, Any]:
    """Run all preflight checks for the specified pipeline stage."""
    report: dict[str, Any] = {"stage": stage, "ok": True}

    report["ffmpeg"] = check_binary("ffmpeg")
    report["ffprobe"] = check_binary("ffprobe")

    source_path, digest = verify_source_audio(workspace, cfg)
    report["source_file"] = str(source_path)
    report["source_sha256"] = digest

    if stage == "asr":
        gpus = query_gpu_vram_mib()
        report["gpus"] = gpus
        min_vram = cfg.asr.primary.min_free_vram_mib
        if gpus and gpus[0]["free_mib"] < min_vram and cfg.llm.auto_unload_ollama_before_asr:
            unloaded = unload_ollama_models(cfg.llm.ollama_base_url)
            report["ollama_unloaded"] = unloaded
            gpus = query_gpu_vram_mib()
            report["gpus"] = gpus

        if cfg.asr.primary.device == "cuda":
            if not gpus:
                raise PreflightError(
                    "No NVIDIA GPU detected via nvidia-smi while asr.primary.device='cuda'."
                )
            free_mib = gpus[0]["free_mib"]
            if free_mib < min_vram:
                raise PreflightError(
                    f"Insufficient free GPU VRAM on {gpus[0]['name']}: "
                    f"{free_mib} MiB free < {min_vram} MiB required. "
                    "Stop llama-server or run `ollama stop <model>` before starting ASR."
                )
    elif stage == "polish":
        model_ids = check_llm_endpoint(cfg)
        report["available_models"] = model_ids
        if model_ids and cfg.llm.model not in model_ids:
            report["model_warning"] = (
                f"Configured model '{cfg.llm.model}' not explicitly listed in /models: {model_ids}"
            )
    else:
        raise ValueError(f"Unknown preflight stage: {stage!r}")

    return report
