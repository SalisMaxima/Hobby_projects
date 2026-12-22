from __future__ import annotations

import threading
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from interview_pipe.config import init_workspace, load_config, load_manifest, update_manifest
from interview_pipe.models import LlmConfig, PrimaryAsrConfig, VadConfig
from interview_pipe.net import _NoRedirectHandler, build_local_opener, validate_loopback_url
from interview_pipe.preflight import PreflightError, run_preflight, verify_source_audio
from interview_pipe.utils import atomic_write_text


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

    prompt_txt = (ws / "prompts" / "system_danish.txt").read_text(encoding="utf-8")
    assert "10. Returnér KUN" in prompt_txt

    cfg = load_config(ws)
    assert cfg.project.language == "da"
    assert cfg.vad.max_utterance_s == 28.0
    assert cfg.llm.num_ctx == 16384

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
    assert load_manifest(tmp_path).source_sha256 == digest
    assert verify_source_audio(tmp_path, cfg)[1] == digest

    audio_file.write_bytes(b"fake-audio-v2")
    with pytest.raises(PreflightError, match="SHA-256 mismatch"):
        verify_source_audio(tmp_path, cfg)


def test_preflight_asr_always_checks_ollama_even_when_vram_high(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    (tmp_path / cfg.audio.source_file).write_bytes(b"fake-audio")

    high_gpu = [{"name": "NVIDIA GeForce RTX 3080", "total_mib": 12288, "free_mib": 10500}]
    with (
        patch("interview_pipe.preflight.check_binary", return_value="/usr/bin/ffmpeg"),
        patch("interview_pipe.preflight.query_gpu_vram_mib", return_value=high_gpu),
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


def test_vad_and_primary_asr_config_validation() -> None:
    for bad in (0.0, 0.1, 28.5):
        with pytest.raises(ValidationError):
            VadConfig(max_utterance_s=bad)
    with pytest.raises(ValidationError):
        VadConfig(target_min_utterance_s=20.0, max_utterance_s=15.0)
    assert VadConfig(target_min_utterance_s=0.2, max_utterance_s=0.2).max_utterance_s == 0.2

    with pytest.raises(ValidationError, match="40-character commit SHA"):
        PrimaryAsrConfig(model="danish-foundation-models/edda-v0.2-duo", revision="main")
    with pytest.raises(ValidationError, match="40-character commit SHA"):
        PrimaryAsrConfig(model="danish-foundation-models/edda-v0.2-duo", revision="")

    local_cfg = PrimaryAsrConfig(model="/models/edda-local", revision="local")
    assert local_cfg.model == "/models/edda-local"


def test_loopback_validation_and_no_redirect_opener() -> None:
    assert validate_loopback_url("http://127.0.0.1:8080/v1")
    assert validate_loopback_url("http://localhost:11434")
    assert validate_loopback_url("http://[::1]:8080/v1")

    for bad_url in (
        "https://api.example.com/v1",
        "http://192.168.1.50:8080/v1",
        "http://user:pass@127.0.0.1:8080/v1",
        "file:///etc/passwd",
    ):
        with pytest.raises(ValueError):
            validate_loopback_url(bad_url)
        with pytest.raises(ValidationError):
            LlmConfig(base_url=bad_url)

    handler = _NoRedirectHandler()
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions")
    with pytest.raises(urllib.error.HTTPError, match="Redirects are disabled"):
        handler.redirect_request(req, None, 302, "Found", {}, "https://evil.example/steal")

    opener = build_local_opener()
    # Passing ProxyHandler({}) removes the default env-reading ProxyHandler in urllib.request
    assert not any(isinstance(h, urllib.request.ProxyHandler) for h in opener.handlers)
    assert any(isinstance(h, _NoRedirectHandler) for h in opener.handlers)


def test_concurrent_atomic_writes_and_locked_manifest_updates(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    target = tmp_path / "work" / "shared.txt"
    errors: list[Exception] = []

    def _writer(i: int) -> None:
        try:
            for j in range(15):
                atomic_write_text(target, f"writer-{i}-iter-{j}\n")
        except Exception as exc:
            errors.append(exc)

    def _manifest_worker(i: int) -> None:
        try:
            update_manifest(tmp_path, lambda m: m.approved_blocks.__setitem__(f"block_{i:03d}", f"h{i}"))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_writer, args=(i,)) for i in range(4)]
    threads += [threading.Thread(target=_manifest_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert target.exists()
    manifest = load_manifest(tmp_path)
    assert len(manifest.approved_blocks) == 10


def test_init_appends_missing_rules_to_existing_gitignore(tmp_path: Path) -> None:
    ws = tmp_path / "existing-repo"
    ws.mkdir()
    gi = ws / ".gitignore"
    gi.write_text("# My rules\n*.log\naudio/\n", encoding="utf-8")

    created = init_workspace(ws)
    assert gi in created
    updated = gi.read_text(encoding="utf-8")
    assert "*.log" in updated
    assert "review/" in updated
    assert "prompts/glossary.yaml" in updated
    assert updated.count("audio/") == 1  # already existed, not duplicated


def test_preflight_indexed_cuda_device_validation() -> None:
    from interview_pipe.preflight import ensure_gpu_ready, parse_cuda_device_index

    assert parse_cuda_device_index("cuda") == 0
    assert parse_cuda_device_index("cuda:1") == 1
    assert parse_cuda_device_index("cpu") is None

    from interview_pipe.models import PipelineConfig

    cfg = PipelineConfig()
    cfg.llm.auto_unload_ollama_before_asr = False
    gpus = [
        {"name": "GPU 0", "total_mib": 12288, "free_mib": 11000},
        {"name": "GPU 1", "total_mib": 12288, "free_mib": 2000},
    ]
    with (
        patch("interview_pipe.preflight.query_gpu_vram_mib", return_value=gpus),
        pytest.raises(PreflightError, match=r"cuda:1"),
    ):
        ensure_gpu_ready(cfg, device="cuda:1", min_free_vram_mib=8000)


def test_local_urlopen_blocks_redirect_and_bypasses_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    import http.server

    from interview_pipe.net import local_urlopen

    class _RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", "https://example.invalid/exfil")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _RedirectHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.handle_request, daemon=True)
    thread.start()
    monkeypatch.setenv("HTTP_PROXY", "http://192.0.2.1:3128")
    try:
        with pytest.raises(urllib.error.HTTPError, match="Redirects are disabled"):
            local_urlopen(f"http://127.0.0.1:{port}/models", timeout=5)
    finally:
        server.server_close()


def test_read_jsonl_resumable_handles_torn_utf8_and_missing_newline(tmp_path: Path) -> None:
    from interview_pipe.utils import read_jsonl_resumable

    # Truncated mid-UTF-8 byte sequence for 'å' (0xc3 0xa5)
    p_utf8 = tmp_path / "utf8_torn.jsonl"
    p_utf8.write_bytes(b'{"utt_id":"utt_00001","text":"p\xc3\xa5"}\n{"utt_id":"utt_00002","text":"p\xc3')
    rows, rewrote = read_jsonl_resumable(p_utf8)
    assert rewrote is True
    assert rows == [{"utt_id": "utt_00001", "text": "på"}]

    # Valid final JSON object missing trailing newline -> must normalize with newline
    p_nl = tmp_path / "no_nl.jsonl"
    p_nl.write_bytes(b'{"utt_id":"utt_00001"}')
    rows2, rewrote2 = read_jsonl_resumable(p_nl)
    assert rewrote2 is True
    assert rows2 == [{"utt_id": "utt_00001"}]
    assert p_nl.read_bytes().endswith(b"\n")
