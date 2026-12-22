"""Preflight environment, SHA-256 provenance, VRAM, and loopback endpoint checks."""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Literal

from .config import load_manifest, update_manifest
from .models import PipelineConfig
from .net import local_urlopen, validate_loopback_url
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

    def _record(m: Any) -> None:
        m.source_file = str(cfg.audio.source_file)
        m.source_sha256 = digest

    update_manifest(workspace, _record)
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


def unload_ollama_models(ollama_base: str = "http://127.0.0.1:11434", timeout_s: int = 10) -> list[str]:
    """Unload any models currently held resident in VRAM by local Ollama.

    Returns the list of unloaded model names. Quietly returns [] if Ollama is unreachable.
    """
    base = validate_loopback_url(ollama_base).rstrip("/")
    try:
        with local_urlopen(f"{base}/api/ps", timeout=timeout_s) as resp:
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
            with local_urlopen(req, timeout=timeout_s):
                unloaded.append(name)
        except (urllib.error.URLError, TimeoutError, OSError):
            continue
    return unloaded


def ensure_asr_gpu_ready(cfg: PipelineConfig) -> dict[str, Any]:
    """Always unload resident Ollama models (if enabled) and independently verify free VRAM."""
    info: dict[str, Any] = {"ollama_unloaded": [], "gpus": []}
    if cfg.llm.auto_unload_ollama_before_asr:
        info["ollama_unloaded"] = unload_ollama_models(cfg.llm.ollama_base_url)

    gpus = query_gpu_vram_mib()
    info["gpus"] = gpus

    if cfg.asr.primary.device == "cuda":
        if not gpus:
            raise PreflightError(
                "No NVIDIA GPU detected via nvidia-smi while asr.primary.device='cuda'."
            )
        min_vram = cfg.asr.primary.min_free_vram_mib
        free_mib = gpus[0]["free_mib"]
        if free_mib < min_vram:
            raise PreflightError(
                f"Insufficient free GPU VRAM on {gpus[0]['name']}: "
                f"{free_mib} MiB free < {min_vram} MiB required. "
                "Stop llama-server or run `ollama stop <model>` before starting ASR."
            )
    return info


def check_llm_endpoint(cfg: PipelineConfig, timeout_s: int = 10) -> list[str]:
    """Verify the loopback-only LLM endpoint responds without proxies or redirects."""
    if cfg.llm.is_ollama:
        base = validate_loopback_url(cfg.llm.ollama_base_url).rstrip("/")
        url = f"{base}/api/tags"
    else:
        base = validate_loopback_url(cfg.llm.base_url).rstrip("/")
        url = f"{base}/models"

    try:
        with local_urlopen(url, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise PreflightError(
            f"LLM endpoint unreachable at {url}: {exc}\n"
            "Start llama-server (scripts/start_llama_server.sh) or Ollama before running Stage 3."
        ) from exc

    if cfg.llm.is_ollama:
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]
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
        gpu_info = ensure_asr_gpu_ready(cfg)
        report.update(gpu_info)
    elif stage == "polish":
        model_ids = check_llm_endpoint(cfg)
        report["available_models"] = model_ids
        if model_ids and cfg.llm.model not in model_ids:
            report["model_warning"] = (
                f"Configured model '{cfg.llm.model}' not explicitly listed by endpoint: {model_ids}"
            )
    else:
        raise ValueError(f"Unknown preflight stage: {stage!r}")

    return report
