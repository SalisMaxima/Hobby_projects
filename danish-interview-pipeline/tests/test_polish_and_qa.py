from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from interview_pipe.config import init_workspace, load_config
from interview_pipe.models import Block, FewShotFile, GlossaryFile, LlmConfig, QaConfig, Utterance
from interview_pipe.polish import (
    call_openai_chat,
    compute_prompt_hash,
    evaluate_qa,
    render_user_prompt,
    run_polish,
    strip_thinking_tags,
)
from interview_pipe.utils import atomic_write_json


def _sample_block(text: str = "Jeg blev født i 1954 i Vester Nebel og startede i skole i 1961.") -> Block:
    u = Utterance(
        utt_id="utt_00001",
        start_ms=12_000,
        end_ms=25_000,
        duration_ms=13_000,
        speaker="Far",
        text=text,
        secondary_text="Jeg blev født i 1954 i Vester Nebel.",
        agreement_score=0.70,
    )
    return Block(
        block_id="block_000",
        index=0,
        start_ms=12_000,
        end_ms=25_000,
        word_count=len(text.split()),
        utterances=[u],
    )


def test_strip_thinking_tags() -> None:
    cleaned, leaked = strip_thinking_tags("<think>Lad os tænke over det...</think>\n\n<!-- 00:12 --> **Far:** Hej.")
    assert leaked is True
    assert "<think>" not in cleaned
    assert cleaned.startswith("<!-- 00:12 -->")

    cleaned_ok, leaked_ok = strip_thinking_tags("<!-- 00:12 --> **Far:** Hej.")
    assert leaked_ok is False
    assert cleaned_ok == "<!-- 00:12 --> **Far:** Hej."


def test_render_user_prompt_includes_alt_only_on_disagreement() -> None:
    blk = _sample_block()
    prompt_with_alt = render_user_prompt(blk, prev_context="Tidligere kontekst.", disagreement_threshold=0.85)
    assert "<previous_context>" in prompt_with_alt
    assert "[ALT:" in prompt_with_alt

    prompt_no_alt = render_user_prompt(blk, prev_context="", disagreement_threshold=0.50)
    assert "<previous_context>" not in prompt_no_alt
    assert "[ALT:" not in prompt_no_alt


def test_evaluate_qa_flags_dropped_year_omission_and_missing_anchors() -> None:
    blk = _sample_block()
    report = evaluate_qa(
        block=blk,
        polished_md="Jeg blev født i Vester Nebel.",
        prev_context="",
        prompt_hash="abc",
        model_id="munin",
        qa_cfg=QaConfig(min_word_ratio=0.68, max_word_ratio=1.15),
        thinking_leaked=True,
    )
    assert report.passed is False
    assert "possible_omission" in report.flags
    assert "dropped_year" in report.flags
    assert set(report.missing_years) == {"1954", "1961"}
    assert "missing_anchors" in report.flags
    assert "thinking_leaked" in report.flags


def test_evaluate_qa_detects_context_bleed() -> None:
    blk = _sample_block("Og så flyttede vi til Odense i 1972 for at arbejde.")
    prev = "Det var sidste sommer i Kolding før vi rejste mod Fyn."
    polished = "<!-- 00:12 --> Det var sidste sommer i Kolding før vi rejste mod Fyn. Så flyttede vi til Odense i 1972."
    report = evaluate_qa(
        block=blk,
        polished_md=polished,
        prev_context=prev,
        prompt_hash="abc",
        model_id="munin",
        qa_cfg=QaConfig(min_word_ratio=0.5, max_word_ratio=2.0),
    )
    assert report.context_bleed is True
    assert "context_bleed" in report.flags


def test_run_polish_repolish_stale_protects_reviewed_files(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)

    b0 = _sample_block("Jeg blev født i 1954 i Vester Nebel og husker gården tydeligt.")
    b1 = _sample_block("Vi rejste til Kolding i 1968 og mødte mange gode folk.").model_copy(
        update={
            "block_id": "block_001",
            "index": 1,
            "utterances": [
                _sample_block("Vi rejste til Kolding i 1968 og mødte mange gode folk.").utterances[0].model_copy(
                    update={"secondary_text": None, "agreement_score": None}
                )
            ],
        }
    )
    atomic_write_json(tmp_path / "blocks" / "block_000.json", b0.model_dump())
    atomic_write_json(tmp_path / "blocks" / "block_001.json", b1.model_dump())

    calls: list[tuple[str, float]] = []

    def fake_llm(sys_msg: str, usr_msg: str, freq_pen: float) -> str:
        calls.append((usr_msg, freq_pen))
        target_part = usr_msg.split("Rens følgende interviewuddrag", 1)[-1]
        if "1954" in target_part:
            return "<!-- 00:12 --> **Far:** Jeg blev født i 1954 i Vester Nebel og husker gården tydeligt."
        return "<!-- 00:12 --> **Far:** Vi rejste til Kolding i 1968 og mødte mange gode folk."

    reports = run_polish(tmp_path, cfg, llm_call_fn=fake_llm)
    assert len(reports) == 2
    assert all(r.passed for r in reports)
    assert len(calls) == 2

    # Human edits block_000 final Markdown
    reviewed_b0 = tmp_path / "review" / "block_000_final.md"
    human_text = "<!-- 00:12 --> **Far:** MIN HÅNDREDIGEREDE TEKST 1954.\n"
    reviewed_b0.write_text(human_text, encoding="utf-8")

    # Update glossary -> makes both blocks stale
    (tmp_path / "prompts" / "glossary.yaml").write_text(
        "entries:\n  - canonical: 'Vester Nebel'\n", encoding="utf-8"
    )
    calls.clear()
    run_polish(tmp_path, cfg, repolish_stale=True, llm_call_fn=fake_llm)

    # Only block_001 (unreviewed) should be re-polished; block_000 must stay untouched!
    assert len(calls) == 1
    assert "1968" in calls[0][0].split("Rens følgende interviewuddrag", 1)[-1]
    assert reviewed_b0.read_text(encoding="utf-8") == human_text


def test_run_polish_retries_on_repetition_loop(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    b0 = _sample_block("Vi arbejdede på værkstedet hele vinteren i 1975.")
    atomic_write_json(tmp_path / "blocks" / "block_000.json", b0.model_dump())

    penalties: list[float] = []

    def looping_then_clean(sys_msg: str, usr_msg: str, freq_pen: float) -> str:
        penalties.append(freq_pen)
        if freq_pen == 0.0:
            return "<!-- 00:12 --> " + "vi arbejdede på værkstedet hele " * 4
        return "<!-- 00:12 --> Vi arbejdede på værkstedet hele vinteren i 1975."

    reports = run_polish(tmp_path, cfg, llm_call_fn=looping_then_clean)
    assert penalties == [0.0, 0.2]
    assert reports[0].repetition_warning is None
    assert reports[0].passed is True


def test_call_openai_chat_payload_for_llama_and_ollama() -> None:
    resp_body = json.dumps({"choices": [{"message": {"content": "Hej"}}]}).encode("utf-8")
    mock_resp = MagicMock()
    mock_resp.read.return_value = resp_body
    mock_resp.__enter__.return_value = mock_resp

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        cfg_llama = LlmConfig(is_ollama=False, disable_thinking=True)
        out = call_openai_chat(cfg_llama, "sys", "usr")
        assert out == "Hej"
        sent = json.loads(mock_open.call_args[0][0].data.decode("utf-8"))
        assert sent["chat_template_kwargs"] == {"enable_thinking": False}

    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        cfg_ollama = LlmConfig(is_ollama=True, num_ctx=16384, disable_thinking=True)
        out = call_openai_chat(cfg_ollama, "sys", "usr")
        assert out == "Hej"
        sent = json.loads(mock_open.call_args[0][0].data.decode("utf-8"))
        assert sent["think"] is False
        assert sent["options"]["num_ctx"] == 16384


def test_prompt_hash_changes_on_glossary_edit() -> None:
    h1 = compute_prompt_hash("sys", GlossaryFile(), FewShotFile(), "m1")
    h2 = compute_prompt_hash(
        "sys",
        GlossaryFile(entries=[{"canonical": "Odense"}]),
        FewShotFile(),
        "m1",
    )
    assert h1 != h2
