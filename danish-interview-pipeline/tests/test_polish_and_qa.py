from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from interview_pipe.blocks import compute_block_content_hash
from interview_pipe.config import init_workspace, load_config
from interview_pipe.models import Block, FewShotFile, GlossaryFile, LlmConfig, QaConfig, Utterance
from interview_pipe.polish import (
    TruncatedResponseError,
    call_ollama_chat,
    call_openai_chat,
    compute_prompt_hash,
    evaluate_qa,
    render_user_prompt,
    run_polish,
    strip_thinking_tags,
)
from interview_pipe.review import generate_review_pack
from interview_pipe.utils import atomic_write_json, atomic_write_text


def _sample_block(
    text: str = "Jeg blev født i 1954 i Vester Nebel og startede i skole i 1961.",
    secondary_text: str | None = "Jeg blev født i 1954 i Vester Nebel.",
    agreement_score: float | None = 0.70,
    block_id: str = "block_000",
    index: int = 0,
) -> Block:
    u = Utterance(
        utt_id="utt_00001",
        start_ms=12_000,
        end_ms=25_000,
        duration_ms=13_000,
        speaker="Far",
        text=text,
        model="danish-foundation-models/edda-v0.2-duo",
        model_revision="6fc9516433a9e8b28910419063e7f352d56aa2ad",
        secondary_text=secondary_text,
        agreement_score=agreement_score,
    )
    return Block(
        block_id=block_id,
        index=index,
        start_ms=12_000,
        end_ms=25_000,
        word_count=len(text.split()),
        content_hash=compute_block_content_hash([u]),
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


def test_evaluate_qa_flags_dropped_year_omission_and_paragraph_anchors() -> None:
    blk = _sample_block()
    # One paragraph has an anchor, second paragraph lacks an anchor, plus an out-of-range anchor
    report = evaluate_qa(
        block=blk,
        polished_md="<!-- 00:12 --> Jeg blev født i Vester Nebel.\n\nAndet afsnit uden anker.\n\n<!-- 05:00 --> Sent.",
        prev_context="",
        prompt_hash="abc",
        model_id="munin",
        qa_cfg=QaConfig(min_word_ratio=0.68, max_word_ratio=1.15),
        thinking_leaked=True,
    )
    assert report.passed is False
    assert "dropped_year" in report.flags
    assert set(report.missing_years) == {"1954", "1961"}
    assert "missing_anchors" in report.flags
    assert "invalid_anchor_timestamp" in report.flags
    assert "05:00" in report.invalid_anchors
    assert "thinking_leaked" in report.flags


def test_evaluate_qa_excludes_speaker_labels_from_word_ratio() -> None:
    blk = _sample_block("Ja det gjorde vi.")
    report = evaluate_qa(
        block=blk,
        polished_md="<!-- 00:12 --> **Far:** Ja, det gjorde vi.",
        prev_context="",
        prompt_hash="abc",
        model_id="munin",
        qa_cfg=QaConfig(min_word_ratio=0.68, max_word_ratio=1.15),
    )
    assert report.raw_words == 4
    assert report.polished_words == 4
    assert report.word_ratio == 1.0
    assert report.passed is True


def test_evaluate_qa_detects_formatted_context_bleed() -> None:
    blk = _sample_block("Og så flyttede vi til Odense i 1972 for at arbejde.")
    prev = "[00:12] Far: Det var sidste sommer i Kolding før vi rejste mod Fyn."
    polished = "<!-- 00:12 --> **Far:** Det var sidste sommer i Kolding før vi rejste mod Fyn. Så flyttede vi til Odense i 1972."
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


def test_review_pack_then_glossary_edit_refreshes_untouched_seed_only(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)

    b0 = _sample_block("Jeg blev født i 1954 i Vester Nebel og husker gården tydeligt.", secondary_text=None, agreement_score=None)
    b1 = _sample_block(
        "Vi rejste til Kolding i 1968 og mødte mange gode folk.",
        secondary_text=None,
        agreement_score=None,
        block_id="block_001",
        index=1,
    )
    atomic_write_json(tmp_path / "blocks" / "block_000.json", b0.model_dump())
    atomic_write_json(tmp_path / "blocks" / "block_001.json", b1.model_dump())

    def fake_llm_v1(sys_msg: str, usr_msg: str, freq_pen: float) -> str:
        target = usr_msg.split("Rens følgende interviewuddrag", 1)[-1]
        if "1954" in target:
            return "<!-- 00:12 --> **Far:** Jeg blev født i 1954 i Vester Nebel og husker gården tydeligt."
        return "<!-- 00:12 --> **Far:** Vi rejste til Kolding i 1968 og mødte mange gode folk."

    reports = run_polish(tmp_path, cfg, llm_call_fn=fake_llm_v1)
    assert all(r.passed for r in reports)

    # Run review-pack BEFORE glossary edit (seeds BOTH block_000_final.md and block_001_final.md)
    generate_review_pack(tmp_path, cfg)

    # Human edits block_000_final.md ONLY; block_001_final.md remains untouched seed
    reviewed_b0 = tmp_path / "review" / "block_000_final.md"
    human_text = "<!-- 00:12 --> **Far:** MIN HÅNDREDIGEREDE TEKST 1954.\n"
    reviewed_b0.write_text(human_text, encoding="utf-8")

    # Update glossary -> both blocks stale
    (tmp_path / "prompts" / "glossary.yaml").write_text(
        "entries:\n  - canonical: 'Vester Nebel'\n", encoding="utf-8"
    )
    calls: list[str] = []

    def fake_llm_v2(sys_msg: str, usr_msg: str, freq_pen: float) -> str:
        calls.append(usr_msg)
        return "<!-- 00:12 --> **Far:** Vi rejste til Kolding i 1968 og mødte rigtig gode folk."

    run_polish(tmp_path, cfg, repolish_stale=True, llm_call_fn=fake_llm_v2)

    # block_000 was edited -> protected; block_001 was untouched seed -> re-polished AND refreshed!
    assert len(calls) == 1
    assert "1968" in calls[0].split("Rens følgende interviewuddrag", 1)[-1]
    assert reviewed_b0.read_text(encoding="utf-8") == human_text
    assert "rigtig gode folk" in (tmp_path / "review" / "block_001_final.md").read_text(encoding="utf-8")


def test_polish_detects_mismatched_draft_sha256(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    b0 = _sample_block("Vi arbejdede i 1975.", secondary_text=None, agreement_score=None)
    atomic_write_json(tmp_path / "blocks" / "block_000.json", b0.model_dump())

    run_polish(tmp_path, cfg, llm_call_fn=lambda s, u, f: "<!-- 00:12 --> **Far:** Vi arbejdede i 1975.")
    # Corrupt draft after QA was written -> normal rerun must NOT skip it
    atomic_write_text(tmp_path / "polished" / "block_000.md", "<!-- 00:12 --> PARTIAL CORRUPT\n")

    calls = 0

    def _regen(s: str, u: str, f: float) -> str:
        nonlocal calls
        calls += 1
        return "<!-- 00:12 --> **Far:** Vi arbejdede i 1975."

    run_polish(tmp_path, cfg, llm_call_fn=_regen)
    assert calls == 1


def test_call_openai_and_ollama_reject_truncation_and_use_native_ollama(tmp_path: Path) -> None:
    # OpenAI-compat normal call
    ok_resp = MagicMock()
    ok_resp.read.return_value = json.dumps(
        {"choices": [{"finish_reason": "stop", "message": {"content": "Hej"}}]}
    ).encode("utf-8")
    ok_resp.__enter__.return_value = ok_resp

    with patch("interview_pipe.polish.local_urlopen", return_value=ok_resp) as mock_open:
        cfg_llama = LlmConfig(is_ollama=False, disable_thinking=True)
        assert call_openai_chat(cfg_llama, "sys", "usr") == "Hej"
        sent = json.loads(mock_open.call_args[0][0].data.decode("utf-8"))
        assert sent["chat_template_kwargs"] == {"enable_thinking": False}

    # OpenAI-compat finish_reason='length' rejected
    trunc_resp = MagicMock()
    trunc_resp.read.return_value = json.dumps(
        {"choices": [{"finish_reason": "length", "message": {"content": "Afbrudt"}}]}
    ).encode("utf-8")
    trunc_resp.__enter__.return_value = trunc_resp
    with (
        patch("interview_pipe.polish.local_urlopen", return_value=trunc_resp),
        pytest.raises(TruncatedResponseError, match="finish_reason='length'"),
    ):
        call_openai_chat(LlmConfig(), "sys", "usr")

    # Ollama native /api/chat sends options.num_ctx and think=False
    ol_ok = MagicMock()
    ol_ok.read.return_value = json.dumps(
        {"done_reason": "stop", "message": {"content": "Hej fra Ollama"}}
    ).encode("utf-8")
    ol_ok.__enter__.return_value = ol_ok
    with patch("interview_pipe.polish.local_urlopen", return_value=ol_ok) as mock_ol:
        cfg_ol = LlmConfig(is_ollama=True, num_ctx=16384, disable_thinking=True)
        assert call_ollama_chat(cfg_ol, "sys", "usr") == "Hej fra Ollama"
        req = mock_ol.call_args[0][0]
        assert req.full_url.endswith("/api/chat")
        sent = json.loads(req.data.decode("utf-8"))
        assert sent["think"] is False
        assert sent["options"]["num_ctx"] == 16384

    # Ollama done_reason='length' rejected
    ol_trunc = MagicMock()
    ol_trunc.read.return_value = json.dumps(
        {"done_reason": "length", "message": {"content": "Afbrudt"}}
    ).encode("utf-8")
    ol_trunc.__enter__.return_value = ol_trunc
    with (
        patch("interview_pipe.polish.local_urlopen", return_value=ol_trunc),
        pytest.raises(TruncatedResponseError, match="done_reason='length'"),
    ):
        call_ollama_chat(LlmConfig(is_ollama=True), "sys", "usr")


def test_run_polish_retries_on_repetition_loop(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    b0 = _sample_block("Vi arbejdede på værkstedet hele vinteren i 1975.", secondary_text=None, agreement_score=None)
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


def test_prompt_hash_changes_on_glossary_edit() -> None:
    h1 = compute_prompt_hash("sys", GlossaryFile(), FewShotFile(), "m1")
    h2 = compute_prompt_hash(
        "sys",
        GlossaryFile(entries=[{"canonical": "Odense"}]),
        FewShotFile(),
        "m1",
    )
    assert h1 != h2


def test_orphan_closing_think_tag_stripped_and_flagged() -> None:
    cleaned, leaked = strip_thinking_tags("Her er min ræsonnering.</think>\n\n<!-- 00:12 --> **Far:** Hej.")
    assert leaked is True
    assert "ræsonnering" not in cleaned
    assert cleaned.startswith("<!-- 00:12 -->")


def test_narrative_colon_preserved_and_all_context_sentences_checked() -> None:
    from interview_pipe.polish import _strip_prefixes_for_bleed

    assert (
        _strip_prefixes_for_bleed("<!-- 03:10 --> Han sagde det sådan: Vi tager hjem.")
        == "Han sagde det sådan: Vi tager hjem."
    )
    assert _strip_prefixes_for_bleed("[03:10] Far: Vi tager hjem.") == "Vi tager hjem."

    blk = _sample_block("Og så flyttede vi til Odense i 1972.", secondary_text=None, agreement_score=None)
    # Bleed copies the FIRST sentence of a 3-sentence context (not just the last sentence)
    prev = (
        "Vi boede på en lille gård ved Kolding i mange år. "
        "Der var altid travlt om sommeren. "
        "Det glemmer jeg aldrig."
    )
    report = evaluate_qa(
        block=blk,
        polished_md="<!-- 00:12 --> Vi boede på en lille gård ved Kolding i mange år. Så flyttede vi til Odense i 1972.",
        prev_context=prev,
        prompt_hash="abc",
        model_id="munin",
        qa_cfg=QaConfig(min_word_ratio=0.5, max_word_ratio=2.0),
    )
    assert report.context_bleed is True


def test_polish_unknown_block_bare_id_threshold_hash_and_qa_reeval(tmp_path: Path) -> None:
    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    b0 = _sample_block("Jeg blev født i 1954 i Vester Nebel.", secondary_text="Jeg blev født i 1954 i Vester Næbel.", agreement_score=0.75)
    atomic_write_json(tmp_path / "blocks" / "block_000.json", b0.model_dump())

    with pytest.raises(ValueError, match="Unknown block ID"):
        run_polish(tmp_path, cfg, target_block="block_999", llm_call_fn=lambda s, u, f: "x")

    # Bare numeric ID "000" resolves to "block_000"
    reps = run_polish(tmp_path, cfg, target_block="000", llm_call_fn=lambda s, u, f: "<!-- 00:12 --> Jeg blev født i Vester Nebel.")
    assert reps[0].block_id == "block_000"
    assert "dropped_year" in reps[0].flags

    # Changing cfg.qa re-evaluates cached draft without re-calling LLM
    cfg.qa.check_years = False
    llm_calls = 0

    def _never_called(s: str, u: str, f: float) -> str:
        nonlocal llm_calls
        llm_calls += 1
        return "unused"

    reps2 = run_polish(tmp_path, cfg, llm_call_fn=_never_called)
    assert llm_calls == 0
    assert "dropped_year" not in reps2[0].flags

    # Lowering disagreement_threshold changes rendered user prompt -> triggers --repolish-stale
    cfg.asr.secondary.disagreement_threshold = 0.50
    regen_calls = 0

    def _regen(s: str, u: str, f: float) -> str:
        nonlocal regen_calls
        regen_calls += 1
        assert "[ALT:" not in u
        return "<!-- 00:12 --> Jeg blev født i 1954 i Vester Nebel."

    run_polish(tmp_path, cfg, repolish_stale=True, llm_call_fn=_regen)
    assert regen_calls == 1


def test_polish_rejects_empty_draft_sha256_on_resume(tmp_path: Path) -> None:
    from interview_pipe.models import QAReport

    init_workspace(tmp_path)
    cfg = load_config(tmp_path)
    b0 = _sample_block("Vi arbejdede i 1975.", secondary_text=None, agreement_score=None)
    atomic_write_json(tmp_path / "blocks" / "block_000.json", b0.model_dump())
    atomic_write_text(tmp_path / "polished" / "block_000.md", "<!-- 00:12 --> Vi arbejdede i 1975.\n")
    qa_no_sha = QAReport(
        block_id="block_000",
        block_content_hash=b0.content_hash,
        prompt_hash="h",
        draft_sha256="",
        model="m",
        raw_words=4,
        polished_words=4,
        word_ratio=1.0,
    )
    atomic_write_json(tmp_path / "polished" / "block_000.qa.json", qa_no_sha.model_dump())

    calls = 0

    def _regen(s: str, u: str, f: float) -> str:
        nonlocal calls
        calls += 1
        return "<!-- 00:12 --> Vi arbejdede i 1975."

    run_polish(tmp_path, cfg, llm_call_fn=_regen)
    assert calls == 1
