from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from interview_pipe.config import init_workspace, load_config, load_manifest
from interview_pipe.preflight import PreflightError, run_preflight, verify_source_audio


def test_init_workspace_scaffolds_and_preserves_existing(tmp_path: Path) -> None:
    ws = tmp_path / "dad-interview"
    created = init_workspace(ws)
    assert created

    for d in ("prompts", "audio/original", "work", "asr", "blocks", "polished", "review", "exports"):
        assert (ws / d).is_dir()

    gitignore = (ws / ".gitignore").read_text(encoding="utf-8")
    assert "audio/" in gitignore
    assert "review/" in gitignore
    assert "prompts/glossary.yaml" in gitignore

    cfg = load_config(ws)
    assert cfg.project.language == "da"
    assert cfg.vad.max_utterance_s == 28.0
    assert cfg.llm.num_ctx == 16384

    # Modify glossary and re-run init -> must NOT overwrite
    glossary = ws / "prompts" / "glossary.yaml"
    glossary.write_text("entries:\n  - canonical: 'Søren'\n", encoding="utf-8")
    created_again = init_workspace(ws)
    assert created_again == []
    assert "Søren" in glossary.read_text(encoding="utf-8")


def test_verify_source_audio_records_and_detects_tampering(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    audio_file = tmp_path / cfg.audio.source_file
    audio_file.write_bytes(b"fake-audio-v1")

    _, digest = verify_source_audio(tmp_path, cfg)
    manifest = load_manifest(tmp_path)
    assert manifest.source_sha256 == digest

    # Same file passes
    _, digest2 = verify_source_audio(tmp_path, cfg)
    assert digest2 == digest

    # Mutated source raises PreflightError
    audio_file.write_bytes(b"fake-audio-v2")
    with pytest.raises(PreflightError, match="SHA-256 mismatch"):
        verify_source_audio(tmp_path, cfg)


def test_preflight_asr_unloads_ollama_when_vram_low(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    (tmp_path / cfg.audio.source_file).write_bytes(b"fake-audio")

    gpu_calls = [
        [{"name": "NVIDIA GeForce RTX 3080", "total_mib": 12288, "free_mib": 2500}],
        [{"name": "NVIDIA GeForce RTX 3080", "total_mib": 12288, "free_mib": 11200}],
    ]
    with (
        patch("interview_pipe.preflight.check_binary", return_value="/usr/bin/ffmpeg"),
        patch("interview_pipe.preflight.query_gpu_vram_mib", side_effect=gpu_calls),
        patch(
            "interview_pipe.preflight.unload_ollama_models",
            return_value=["munin-qwen3.5-9b"],
        ) as mock_unload,
    ):
        report = run_preflight(tmp_path, cfg, stage="asr")

    assert report["ok"] is True
    assert report["ollama_unloaded"] == ["munin-qwen3.5-9b"]
    mock_unload.assert_called_once()


def test_preflight_asr_fails_when_vram_stays_insufficient(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    (tmp_path / cfg.audio.source_file).write_bytes(b"fake-audio")

    low_gpu = [{"name": "NVIDIA GeForce RTX 3080", "total_mib": 12288, "free_mib": 3000}]
    with (
        patch("interview_pipe.preflight.check_binary", return_value="/usr/bin/ffmpeg"),
        patch("interview_pipe.preflight.query_gpu_vram_mib", return_value=low_gpu),
        patch("interview_pipe.preflight.unload_ollama_models", return_value=[]),
        pytest.raises(PreflightError, match="Insufficient free GPU VRAM"),
    ):
        run_preflight(tmp_path, cfg, stage="asr")
