"""Pydantic v2 data models and configuration schemas for interview-pipe."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ProjectConfig(BaseModel):
    name: str = "Fars livshistorie"
    language: str = "da"
    workspace_dir: str = "~/dad-interview"


class AudioConfig(BaseModel):
    source_file: str = "audio/original/interview.mp3"
    stereo_speaker_split: bool = False
    highpass_hz: int = 80
    loudnorm_target_i: float = -16.0
    loudnorm_tp: float = -1.5
    loudnorm_lra: float = 11.0
    default_speaker: str = "Far"
    left_channel_speaker: str = "Far"
    right_channel_speaker: str = "Interviewer"


class VadConfig(BaseModel):
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 450
    speech_pad_ms: int = 200
    target_min_utterance_s: float = 8.0
    max_utterance_s: float = 28.0
    merge_gap_ms: int = 1200
    cpu_threads: int = 6


class DiarizationConfig(BaseModel):
    enabled: bool = True
    model: str = "pyannote/speaker-diarization-3.1"
    num_speakers: int | None = 2
    min_overlap_ratio: float = 0.80
    speaker_map: dict[str, str] = Field(
        default_factory=lambda: {"SPEAKER_00": "Far", "SPEAKER_01": "Interviewer"}
    )


class PrimaryAsrConfig(BaseModel):
    model: str = "danish-foundation-models/edda-v0.2-duo"
    dtype: str = "float16"
    device: str = "cuda"
    use_prev_prompt: bool = True
    max_prompt_gap_ms: int = 3000
    min_free_vram_mib: int = 8000
    repetition_trim_ms: int = 200


class SecondaryAsrConfig(BaseModel):
    enabled: bool = False
    backend: Literal["gguf", "onnx", "nemo"] = "gguf"
    model: str = "KlangAI/pianissimo-da-gguf"
    gguf_path: str = ""
    transcribe_cli: str = "transcribe-cli"
    disagreement_threshold: float = 0.85


class AsrConfig(BaseModel):
    primary: PrimaryAsrConfig = Field(default_factory=PrimaryAsrConfig)
    secondary: SecondaryAsrConfig = Field(default_factory=SecondaryAsrConfig)


class BlocksConfig(BaseModel):
    target_min_words: int = 450
    target_max_words: int = 650
    hard_max_words: int = 750
    preferred_pause_ms: int = 1500
    prev_context_utterances: int = 3


class LlmConfig(BaseModel):
    base_url: str = "http://localhost:8080/v1"
    model: str = "munin-qwen3.5-9B.Q5_K_M.gguf"
    temperature: float = 0.18
    top_p: float = 0.9
    num_ctx: int = 16384
    max_tokens: int = 4096
    disable_thinking: bool = True
    is_ollama: bool = False
    timeout_s: int = 180
    max_retries: int = 3
    auto_unload_ollama_before_asr: bool = True
    ollama_base_url: str = "http://localhost:11434"


class QaConfig(BaseModel):
    min_word_ratio: float = 0.68
    max_word_ratio: float = 1.15
    check_years: bool = True
    check_context_bleed: bool = True


class PipelineConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VadConfig = Field(default_factory=VadConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    blocks: BlocksConfig = Field(default_factory=BlocksConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    qa: QaConfig = Field(default_factory=QaConfig)


class Manifest(BaseModel):
    source_file: str = ""
    source_sha256: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    stages: dict[str, Any] = Field(default_factory=dict)
    approved_blocks: list[str] = Field(default_factory=list)


class Utterance(BaseModel):
    utt_id: str
    start_ms: int
    end_ms: int
    duration_ms: int
    gap_before_ms: int = 0
    forced_split: bool = False
    speaker: str | None = None
    text: str = ""
    model: str = ""
    warnings: list[str] = Field(default_factory=list)
    secondary_text: str | None = None
    agreement_score: float | None = None


class Block(BaseModel):
    block_id: str
    index: int
    start_ms: int
    end_ms: int
    word_count: int
    utterances: list[Utterance]
    prev_context_raw: str = ""


class QAReport(BaseModel):
    block_id: str
    prompt_hash: str
    model: str
    raw_words: int
    polished_words: int
    word_ratio: float
    missing_years: list[str] = Field(default_factory=list)
    uncertainty_count: int = 0
    has_anchors: bool = False
    context_bleed: bool = False
    thinking_leaked: bool = False
    repetition_warning: str | None = None
    flags: list[str] = Field(default_factory=list)
    passed: bool = True


class GlossaryEntry(BaseModel):
    canonical: str
    misheard_as: list[str] = Field(default_factory=list)
    category: str = ""
    notes: str = ""


class GlossaryFile(BaseModel):
    entries: list[GlossaryEntry] = Field(default_factory=list)


class FewShotExample(BaseModel):
    raw: str
    polished: str
    note: str = ""


class FewShotFile(BaseModel):
    examples: list[FewShotExample] = Field(default_factory=list)
