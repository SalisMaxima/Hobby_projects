# Local Danish Life-Story Interview Pipeline — Implementation Specification

- **Status:** Draft v1.0
- **Target Host:** Linux Mint (Ubuntu LTS base), NVIDIA RTX 3080 (12 GB VRAM), 32 GB System RAM
- **Primary Models:**
  - ASR (Primary): `danish-foundation-models/edda-v0.2-duo` (Apache 2.0, 2.35B Whisper large-v3 + large-v3-turbo joint beam-search ensemble)
  - ASR (Optional Secondary): `KlangAI/pianissimo-da` (CC BY 4.0, 600M FastConformer-TDT — via `KlangAI/pianissimo-da-gguf` / `transcribe.cpp`, `KlangAI/pianissimo-da-onnx`, or NeMo)
  - LLM Polish: `danish-foundation-models/munin-qwen3.5-9B` (Apache 2.0, GGUF quantization e.g. `mradermacher/munin-qwen3.5-9B-GGUF:Q5_K_M` or `:Q6_K`)
  - VAD / Optional Diarization: Silero VAD (`silero-vad`) + optional `pyannote/speaker-diarization-3.1`

---

## 1. Purpose, Scope & Design Principles

This specification defines a **100% local, privacy-preserving, resumable pipeline** for transforming long-form spoken Danish life-story interviews into faithful, readable written Danish while preserving the speaker's voice, phrasing, facts, and dates.

### 1.1 Core Design Principles

1. **Zero Cloud Leakage:** Audio and transcripts never leave the local machine. Private recordings and personal transcripts are excluded from version control via `.gitignore`.
2. **Source Immutability:** Original audio files are treated as read-only inputs tracked by SHA-256 checksum; human-reviewed files in `review/` are never overwritten by automated reruns.
3. **Sequential GPU Discipline (12 GB VRAM Budget):** Only one GPU-heavy model occupies VRAM at a time, enforced by automated VRAM preflight checks and explicit model unloading (including stopping any Ollama-resident model before ASR).
4. **No Blind Audio Cuts:** Utterances are segmented at natural speech pauses using Voice Activity Detection (VAD) capped at `<= 28 s` (inside Whisper's 30 s window) rather than fixed wall-clock slices.
5. **Auditability & Anti-Hallucination Guardrails:** Every polished block retains timestamp anchors back to the master audio and passes automated word-ratio, year/number-preservation, and repetition checks before human review.

### 1.2 Non-Goals

- Real-time / streaming transcription.
- Cloud-hosted ASR or LLM APIs.
- Automatic literary rewriting that alters facts or flattens personal dialect into generic prose.

---

## 2. Critical Fixes Over the Baseline Proposal

This specification resolves the following defects identified during technical review of the initial pipeline draft:

| # | Defect in Baseline Proposal | Impact | Resolution in This Spec |
|---|---|---|---|
| 1 | `transcribe_all.py` passes `chunk_length_s=30, stride_length_s=5, return_timestamps=True` to `edda-v0.2-duo` and reads `result.get("chunks", [])` | **Showstopper:** `edda-v0.2-duo`'s custom `pipeline_edda_duo.py` returns `{"text": ...}` (no `chunks` key) and slices >30 s audio into hard 30 s windows. Writes empty `.txt` files or crashes. | Segment audio first with **Silero VAD** into `<= 28 s` pause-bounded utterances with exact `[start_ms, end_ms]` timestamps; call `model.transcribe(...)` directly per utterance. |
| 2 | `ollama run hf.co/danish-foundation-models/munin-qwen3.5-9B` | **Showstopper:** The official repo only hosts BF16 safetensors; Ollama `hf.co/` requires a GGUF repository. | Pin a GGUF repo + quant tag (e.g., `hf.co/mradermacher/munin-qwen3.5-9B-GGUF:Q5_K_M` or `:Q6_K`) or run `llama-server` on a local `.gguf` file. |
| 3 | `pianissimo chunks/chunk_000.wav --language da --format srt` | **Showstopper:** No `pianissimo` CLI binary exists for `KlangAI/pianissimo-da`. | Integrate `KlangAI/pianissimo-da` via real runtimes: `transcribe-cli` (`pianissimo-da-gguf`), `onnx-asr` (`pianissimo-da-onnx`), or NeMo (`ASRModel.from_pretrained`, supporting `boosting_tree` vocabulary). |
| 4 | Overview promises overlap, but Stage 1 uses `ffmpeg -f segment -segment_time 240 -c copy` | **Data loss:** Zero overlap; cuts blindly mid-word every 240 s, and Edda cuts again every 30 s. | Replace fixed-time splitting with VAD utterance segmentation + pause-aligned semantic editing blocks (~3–4 min) with read-only overlap context across LLM blocks. |
| 5 | No speaker diarization | **Transcript corruption:** Interviewer questions and backchannels merge into the dad's monologue, scrambling pronouns and flow. | Add optional Stage 1.5 diarization (`pyannote/speaker-diarization-3.1`) or stereo L/R channel split when recorded on dual tracks. |
| 6 | Stage 1 does not normalize audio levels or filter rumble | **Lower ASR accuracy:** Quiet/distant speech and low-frequency room rumble degrade WER. | Apply `highpass=f=80` + EBU R128 loudness normalization (`loudnorm=I=-16:TP=-1.5:LRA=11`) to the working master WAV while preserving the untouched original. |
| 7 | Ollama default `num_ctx` not set; Qwen3.5 thinking mode not disabled | **Silent truncation / `<think>` leakage:** Ollama defaults to a small context window (truncating glossary/chunk tail), and Qwen3.5 reasoning tokens can loop or leak into `.md` output. | Explicitly set `num_ctx: 16384`, disable thinking mode (`think: false` / `--reasoning-budget 0` / `enable_thinking: false`), and add a defensive `<think>` stripper + warning log. |
| 8 | Hardcoded Ollama `/api/chat` response parsing, no timeout/retry, non-atomic writes, no QA checks | **Fragility & silent omissions:** Switching to `llama.cpp` breaks JSON parsing; crashed runs leave partial files that resume skips; 9B omissions/hallucinations go undetected. | Standardize on OpenAI-compatible `/v1/chat/completions`, use atomic `.tmp` writes, add retries/timeouts, and run automated QA guardrails (`qa_report.json`). |
| 9 | Raw timestamps fed to LLM without schema; `meld` diff of raw lines vs Markdown paragraphs | **Poor review ergonomics:** Timestamps are dropped or mangled; `meld` shows a 100% red/green wall of noise; no quick audio verification for `[?]` flags. | Preserve paragraph-level timestamp anchors (`<!-- 04:12 -->`) and generate a local static HTML review page with side-by-side alignment and clickable `<audio>` jump links to `master_16k.wav`. |
| 10 | `deactivate` claimed to free VRAM; Ollama daemon holds VRAM; naive `cat` assembly | **OOM & assembly glitches:** `deactivate` does not release GPU memory; background Ollama can OOM ASR reruns; `cat` skips validation of missing blocks or unresolved `[?]`. | Explicit preflight VRAM checks + `ollama stop` before ASR; validated export command verifying contiguous blocks and unresolved `[?]` flags. |

---

## 3. System Architecture & End-to-End Dataflow

```mermaid
flowchart TD
    A["Stage 0: Preflight & Init<br/>(ffmpeg, CUDA/VRAM check, unload Ollama, SHA-256 manifest)"]
    B["Stage 1: Audio Preprocess & VAD<br/>(highpass 80Hz, loudnorm, 16kHz mono WAV + Silero VAD <= 28s)"]
    C["Stage 1.5 (Optional): Diarization<br/>(pyannote 3.1 or L/R track split -> speaker labels)"]
    D["Stage 2: Local ASR<br/>(edda-v0.2-duo + optional pianissimo-da dual-ref)"]
    E["Stage 2.5: Semantic Block Builder<br/>(group utterances into 3-4 min blocks at long pauses)"]
    F["Stage 3: LLM Polish & Guardrails<br/>(munin-qwen3.5-9B GGUF + glossary + few-shot + sliding context)"]
    G["Stage 4: Interactive Review & Feedback Loop<br/>(HTML audio-jump review + editable final.md -> update glossary/few-shot)"]
    H["Stage 5: Validation & Final Export<br/>(completeness check, [?] check, reader & archival Markdown / DOCX)"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G -- "Update glossary / few-shot<br/>Re-polish unreviewed blocks only" --> F
    G --> H
```

### 3.1 Sequential VRAM Budget (RTX 3080 — 12 GB VRAM)

Linux Mint desktop compositor (Cinnamon/X11 or Wayland) typically reserves `0.4–1.0 GB` VRAM, leaving **`~11.0 GB` usable VRAM**.

| Stage | GPU Resident Workload | Est. Peak VRAM | Teardown Requirement Before Next Stage |
|---|---|---:|---|
| Stage 1 (VAD) | Silero VAD (CPU or tiny GPU) | `< 0.2 GB` | Run on CPU by default |
| Stage 1.5 (Diarization) | `pyannote/speaker-diarization-3.1` | `~1.5–2.5 GB` | Separate subprocess exit |
| Stage 2A (Primary ASR) | `edda-v0.2-duo` (fp16, 2.35B, 5 beams, batch=1–4) | `~5.5–7.0 GB` | Process exit + `torch.cuda.empty_cache()` |
| Stage 2B (Optional ASR) | `pianissimo-da-gguf` (`Q8_0`, 740 MB) or `onnx` (CPU) | `0 GB` (CPU) or `~1.2 GB` (GPU) | Process exit |
| Stage 3 (LLM Polish) | `munin-qwen3.5-9B` `Q5_K_M` (6.7 GB) or `Q6_K` (7.7 GB) + `num_ctx=16384` (Q8_0 KV cache) | `~8.2–10.0 GB` | `ollama stop <model>` or stop `llama-server` before any ASR rerun |

> **Rule:** Stage 2 and Stage 3 MUST run as separate OS processes. Before Stage 2 starts, `preflight` checks free VRAM via `nvidia-smi` (minimum `8000 MiB` free) and optionally calls Ollama's API with `keep_alive: 0` if an LLM is still resident.

---

## 4. Repository & Workspace Layout

Separate **versioned pipeline code/templates** from **private interview data**.

### 4.1 Code Directory (in Git Repository)

```text
danish-interview-pipeline/
├── IMPLEMENTATION_SPEC.md          # This specification
├── pyproject.toml                  # CLI entrypoint (`interview-pipe`) & pinned deps
├── config.example.yaml             # Default pipeline configuration template
├── prompts/
│   ├── system_danish.txt           # Base system prompt template
│   ├── glossary.example.yaml       # Structured glossary template
│   └── few_shot.example.yaml       # Few-shot before/after examples template
└── src/interview_pipe/
    ├── cli.py                      # Click/Typer CLI router
    ├── config.py                   # Pydantic config & manifest schemas
    ├── preflight.py                # GPU/VRAM, ffmpeg, Ollama unload checks
    ├── audio.py                    # ffmpeg preprocessing + Silero VAD
    ├── diarize.py                  # Optional pyannote / stereo channel labeling
    ├── asr_edda.py                 # edda-v0.2-duo utterance transcriber
    ├── asr_pianissimo.py           # Optional pianissimo-da (transcribe.cpp / onnx / nemo)
    ├── blocks.py                   # Pause-aware semantic block assembler
    ├── polish.py                   # OpenAI-compatible LLM client + QA guardrails
    ├── review.py                   # Static HTML side-by-side + audio-jump generator
    └── export.py                   # Final validation & Markdown/DOCX assembler
```

### 4.2 Local Interview Workspace (Outside Git or `.gitignore`d, e.g., `~/dad-interview/`)

```text
~/dad-interview/
├── config.yaml                     # Interview-specific settings & speaker map
├── manifest.json                   # SHA-256 hashes, stage states, prompt hashes
├── prompts/
│   ├── system_danish.txt           # Active system prompt
│   ├── glossary.yaml               # Real names, places, employers, misheard aliases
│   └── few_shot.yaml               # Curated recurring voice/grammar corrections
├── audio/
│   ├── original/                   # READ-ONLY untouched source file(s)
│   └── master_16k.wav              # Normalized 16 kHz mono PCM16 working master
├── work/
│   ├── vad_utterances.jsonl        # Utterance boundaries [start_ms, end_ms]
│   └── diarized_utterances.jsonl   # Utterances + speaker IDs/labels
├── asr/
│   ├── edda_utterances.jsonl       # Primary ASR per utterance (resumable append)
│   ├── pianissimo_utterances.jsonl # Optional secondary ASR per utterance
│   └── merged_utterances.jsonl     # Aligned primary+secondary + disagreement score
├── blocks/
│   └── block_000.json              # Grouped ~3-4 min editing blocks + timestamps
├── polished/
│   ├── block_000.md                # LLM output (with <!-- MM:SS --> anchors)
│   └── block_000.qa.json           # Automated QA metrics & flags
├── review/
│   ├── block_000_review.html       # Local side-by-side viewer with audio jump
│   └── block_000_final.md          # Human-edited final (PROTECTED from overwrite)
└── exports/
    ├── livshistorie_samlet.md      # Clean reader edition
    └── livshistorie_arkiv.md       # Archival edition with timestamps & speaker tags
```

---

## 5. Detailed Stage Specifications

### 5.1 Stage 0: Environment Setup & Preflight

#### Isolated Python Environments
- **ASR + Audio Environment (`.venv-asr`, Python 3.11 or 3.12):**
  - Pin tested versions to prevent `trust_remote_code=True` regressions:
    - `torch` + `torchaudio` (CUDA wheel matching host NVIDIA driver, e.g., `cu124` or `cu126`)
    - `transformers==4.57.*` (or verified `5.10.*`, both explicitly tested by `edda-v0.2-duo` authors)
    - `accelerate`, `soundfile`, `numpy`, `pydantic`, `pyyaml`, `typer`
    - `silero-vad`
    - Optional extras: `pyannote.audio` (diarization), `onnx-asr[cpu,hub]` (CPU Pianissimo-da).
- **LLM Runtime (System-level, no Python ML deps required):**
  - **Option A (Ollama):** Install Ollama on Linux Mint and pull an actual GGUF build:
    ```bash
    ollama pull hf.co/mradermacher/munin-qwen3.5-9B-GGUF:Q5_K_M
    # Or Q6_K (7.7 GB) for slightly higher Danish fidelity within 12 GB VRAM:
    # ollama pull hf.co/mradermacher/munin-qwen3.5-9B-GGUF:Q6_K
    ```
  - **Option B (`llama.cpp` / `llama-server`, Recommended for maximum control):**
    ```bash
    llama-server \
      --hf-repo mradermacher/munin-qwen3.5-9B-GGUF \
      --hf-file munin-qwen3.5-9B.Q5_K_M.gguf \
      --ctx-size 16384 \
      --n-gpu-layers 99 \
      --cache-type-k q8_0 --cache-type-v q8_0 \
      --reasoning-budget 0 \
      --port 8080
    ```
    *Note:* `llama-server` provides deterministic `--ctx-size`, `--cache-type-k/v`, and `--reasoning-budget 0` (hard-disabling thinking loops), and exposes the exact same `/v1/chat/completions` endpoint as Ollama.

#### Preflight Command (`interview-pipe preflight --stage <asr|polish>`)
1. Verify `ffmpeg` and `ffprobe` exist on `PATH`.
2. Verify source audio exists in `audio/original/` and record/verify its SHA-256 in `manifest.json`.
3. Query `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`.
4. If `--stage asr` and free VRAM `< 8000 MiB`: check if Ollama is running; if configured (`auto_unload_ollama: true`), send `POST /api/generate` with `keep_alive: 0` for any loaded model (via `GET /api/ps`) and re-check VRAM. Fail loudly with actionable instructions if VRAM remains insufficient.
5. If `--stage polish`: ping `<llm_base_url>/models` and verify the configured model is reachable.

---

### 5.2 Stage 1: Audio Preprocessing & VAD Utterance Segmentation

#### 5.2.1 Audio Normalization
Convert `audio/original/<input>` into `audio/master_16k.wav`:
```bash
ffmpeg -y -i audio/original/interview.mp3 \
  -vn -ac 1 -ar 16000 \
  -af "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11" \
  -c:a pcm_s16le audio/master_16k.wav
```
- **Dual-track mode (`stereo_speaker_split: true`):** If recorded with two separate microphones on Left/Right channels, extract `master_ch0_16k.wav` and `master_ch1_16k.wav` independently and skip statistical diarization (speaker attribution becomes exact).
- **Pilot mode (`--pilot-seconds 300`):** Optionally generate `master_16k.wav` from only the first 5 minutes (`-t 300`) so the entire pipeline can be validated end-to-end before running a multi-hour recording.

#### 5.2.2 Silero VAD Segmentation
Run Silero VAD on `audio/master_16k.wav` (CPU) to produce speech segments:
- Parameters (configurable in `config.yaml`):
  - `min_speech_duration_ms: 250`
  - `min_silence_duration_ms: 450` (splits cleanly on natural breath pauses)
  - `speech_pad_ms: 200` (prevents clipping word onsets/tails)
  - `target_min_utterance_s: 8.0` (merge adjacent short speech spurts separated by `< 1.2 s` silence so Whisper has enough acoustic context)
  - `max_utterance_s: 28.0` (hard ceiling strictly below Edda's 30 s window)
- **Fallback for uninterrupted monologues > 28 s:** If a continuous speech segment exceeds `28.0 s`, locate the lowest-energy RMS frame in the `[18 s, 27 s]` window and split there, marking `forced_split: true` in metadata so downstream review knows to watch that seam.

#### 5.2.3 Output Schema (`work/vad_utterances.jsonl`)
One JSON object per line:
```json
{
  "utt_id": "utt_00001",
  "start_ms": 1420,
  "end_ms": 19860,
  "duration_ms": 18440,
  "gap_before_ms": 1420,
  "forced_split": false
}
```

---

### 5.3 Stage 1.5 (Optional): Speaker Diarization

- Enabled via `diarization.enabled: true` in `config.yaml` (recommended for any 2+ person interview).
- Runs `pyannote/speaker-diarization-3.1` on `audio/master_16k.wav` (with optional `num_speakers: 2` hint when known) using an isolated subprocess.
- Assigns each VAD utterance in `work/vad_utterances.jsonl` to the speaker with maximum temporal overlap; if a VAD utterance spans a speaker turn (`overlap_ratio < 0.80`), split the utterance at the diarization turn boundary.
- Maps raw IDs (`SPEAKER_00`, `SPEAKER_01`) to human-readable labels via `config.yaml` (e.g., `Far`, `Interviewer`), with a helper command `interview-pipe preview-speakers` that prints 3 sample timestamps per speaker so the user can assign names accurately.
- **Note:** `pyannote/speaker-diarization-3.1` is gated on Hugging Face and requires a local `HF_TOKEN` once to download weights; after initial download, inference is 100% offline. If disabled, all utterances default to `speaker: "Far"`.

---

### 5.4 Stage 2: Local Danish ASR

#### 5.4.1 Primary ASR: `danish-foundation-models/edda-v0.2-duo`
Do **not** rely on `pipeline(..., return_timestamps=True)` or pass >30 s audio. Load the model directly:
```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
import soundfile as sf
import torch

repo = "danish-foundation-models/edda-v0.2-duo"
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    repo, trust_remote_code=True, dtype=torch.float16
).to("cuda")
processor = AutoProcessor.from_pretrained(repo)
```
For each utterance in `work/diarized_utterances.jsonl` (skipping `utt_id`s already written in `asr/edda_utterances.jsonl`):
1. Slice the exact sample range `[start_sample:end_sample]` directly from `audio/master_16k.wav` using `soundfile.read(..., start=..., frames=..., dtype="float32")` (avoids writing thousands of tiny temporary WAV files).
2. **Previous-text context conditioning (`prompt`):**
   - `edda-v0.2` components were explicitly trained with Whisper's `<|startofprev|>` slot on the same speaker's preceding utterance.
   - Pass the previous utterance's transcript as context **only when** `same_speaker == True` AND `gap_before_ms <= 3000` AND the previous utterance did not trigger a repetition warning. Reset prompt on speaker change or long pause to prevent error cascades.
   - *(Implementation verification note: inspect `modeling_edda_duo.py`'s `transcribe()` signature at setup time; if `prompt=` is exposed on `pipeline` or `transcribe()`, use it directly, otherwise fall back cleanly to unprompted `model.transcribe([audio], processor)`.)*
3. **Repetition-loop detector:** Inspect decoded text for 3+ consecutive repeated n-grams (3–8 words). If detected (the known 0.2–0.3% Whisper silence-loop failure mode), retry once with empty prompt and slightly trimmed leading/trailing silence; if still flagged, record `asr_warning: "repetition_detected"`.
4. Append one JSON line atomically (flush + fsync) to `asr/edda_utterances.jsonl`:
   ```json
   {
     "utt_id": "utt_00001",
     "start_ms": 1420,
     "end_ms": 19860,
     "speaker": "Far",
     "text": "Jamen jeg er født i...",
     "model": "danish-foundation-models/edda-v0.2-duo",
     "warnings": []
   }
   ```

#### 5.4.2 Optional Secondary ASR: `KlangAI/pianissimo-da` (Dual-Reference Mode)
Because `Pianissimo-da` uses a completely different architecture (600M FastConformer-TDT trained on ~70,000 h Danish, vs. Edda's Whisper Seq2Seq ensemble), combining them provides strong cross-architecture error detection.

Supported backends (configured via `asr.secondary.backend`):
1. **`gguf` (Recommended — zero Python ML conflicts):** Runs `transcribe-cli` from `transcribe.cpp` with `KlangAI/pianissimo-da-gguf` (`pianissimo-da-Q8_0.gguf`, 740 MB).
2. **`onnx` (Lightest Python option, CPU):** Uses `onnx-asr` with `KlangAI/pianissimo-da-onnx` (`int8`, 684 MB).
3. **`nemo` (GPU + Custom Vocabulary Phrase Boosting):** Uses `nemo_toolkit[asr]` in a separate `.venv-nemo` venv, automatically injecting canonical terms from `prompts/glossary.yaml` into NeMo's `boosting_tree.key_phrases_list`!

**Disagreement Alignment (`asr/merged_utterances.jsonl`):**
- Transcribe the same VAD utterances with `pianissimo-da`.
- Compute normalized token-level similarity (`difflib.SequenceMatcher` ratio or WER proxy) between `edda` and `pianissimo` for each utterance.
- Store `secondary_text` and `agreement_score` (`0.0–1.0`). Only utterances with `agreement_score < 0.85` (configurable) are annotated with the secondary hypothesis when passed to Stage 3, keeping the LLM prompt concise and high-signal.

---

### 5.5 Stage 2.5: Pause-Aware Semantic Block Assembly

Group consecutive utterances from `asr/merged_utterances.jsonl` into LLM editing blocks (`blocks/block_NNN.json`):
- **Target size:** `450–650 words` (~3–4 minutes of natural Danish speech), hard cap `750 words`.
- **Break selection:** Once a block reaches `>= 450 words`, scan forward up to `750 words` and split at the utterance with the highest split score:
  1. Longest silence gap (`gap_before_ms >= 1500 ms`), especially combined with a speaker change (e.g., new question from Interviewer).
  2. Utterance ending in sentence-terminal punctuation (`.`, `?`, `!`).
- **Context bridge:** Store the last 2–3 utterances of `block_{N-1}` as `prev_context_raw` (and at runtime in Stage 3, prefer the last 2–3 sentences of `polished/block_{N-1}.md` as read-only context).

---

### 5.6 Stage 3: Local LLM Polishing (`munin-qwen3.5-9B`) & QA Guardrails

#### 5.6.1 Unified OpenAI-Compatible API Client
Both Ollama (`http://localhost:11434/v1/chat/completions`) and `llama-server` (`http://localhost:8080/v1/chat/completions`) expose the OpenAI Chat Completions schema. `polish.py` targets `/v1/chat/completions` exclusively, eliminating backend-specific response parsing bugs.

Required request settings:
- `temperature: 0.15` (configurable `0.15–0.25`)
- `top_p: 0.9`
- `max_tokens: 4096` (covers a 750-word Danish block with generous margin)
- **Context length & thinking suppression:**
  - When targeting `llama-server`: pass `chat_template_kwargs: {"enable_thinking": false}` (alongside `--ctx-size 16384 --reasoning-budget 0` at server startup).
  - When targeting Ollama: pass Ollama options via a Modelfile (`PARAMETER num_ctx 16384`) or native request option (`think: false`, `options.num_ctx: 16384`).
- **Defensive sanitization:** Strip any `<think>...</think>` block if emitted despite suppression, and record `thinking_leaked: true` in `block_NNN.qa.json` so the user fixes their server flags immediately.
- **Resilience:** `timeout=180s`, up to 3 retries with exponential backoff on connection/5xx errors, atomic write (`block_NNN.md.tmp` -> `os.replace()`).

#### 5.6.2 Prompt & Glossary Architecture
1. **`prompts/system_danish.txt`** — Preserves facts, dates, names, and personal voice while clarifying:
   - Exact handling of speaker labels (`**Far:**`, `**Interviewer:**`, or narrator-only mode if interviewer questions are excluded/formatted as subheadings).
   - Exact handling of timestamp anchors: retain one `<!-- MM:SS -->` HTML comment at the start of each paragraph (derived from the first utterance in that paragraph) so timestamps stay invisible in rendered Markdown but clickable in review!
   - Explicit instruction on `<previous_context>`: *read for tone/pronoun continuity only; NEVER repeat or summarize it in the output*.
   - Explicit instruction on dual-ASR hints (`[ALT: ...]`) when present: choose the variant consistent with context and glossary, or mark `[?]` if genuinely ambiguous.
2. **`prompts/glossary.yaml`** — Structured, high-signal glossary:
   ```yaml
   entries:
     - canonical: "Vester Nebel"
       misheard_as: ["Vester Næbel", "vester nebel"]
       category: "sted"
       notes: "Barndomsby ved Kolding"
     - canonical: "A/S Thomas B. Thrige"
       misheard_as: ["Thomas B. Trige", "Trige"]
       category: "arbejdsplads"
   ```
   Formatted cleanly into the system prompt so the 9B model knows both the exact spelling and common phonetic ASR confusions.
3. **`prompts/few_shot.yaml`** — Capped at **3–8 concise before/after pairs** illustrating recurring voice/dialect habits to preserve and filler patterns to remove.
4. **Prompt Fingerprint:** Compute `prompt_hash = sha256(system_danish.txt + glossary.yaml + few_shot.yaml + model_id)`. Store it in `polished/block_NNN.qa.json`.

#### 5.6.3 Automated QA Guardrails (`polished/block_NNN.qa.json`)
Every polished block is automatically checked immediately after generation:

| Check | Rule / Threshold | Action on Violation |
|---|---|---|
| **Word-Count Ratio** | `polished_words / raw_words` expected in `[0.68, 1.15]` | Flag `possible_omission` (`< 0.68`) or `possible_hallucination` (`> 1.15`) |
| **Year & Number Retention** | Extract 4-digit years (`18\d\d\|19\d\d\|20\d\d`) from raw ASR; check presence in polished output | Flag `dropped_year` with list of missing years |
| **Repetition Loop** | Any 5+ word n-gram repeated `>= 3` times consecutively | Flag `llm_repetition_loop`; auto-retry once with `frequency_penalty: 0.2` |
| **Uncertainty Count** | Count `[?]` occurrences | Record `uncertainty_count` for review triage |
| **Anchor Integrity** | Verify at least one `<!-- MM:SS -->` anchor present | Flag `missing_anchors` |
| **Context Bleed** | Check if the first sentence duplicates the last sentence of `<previous_context>` | Flag `context_bleed` |

Blocks failing any check are still saved for inspection, highlighted in `interview-pipe status` and in the Stage 4 HTML review UI.

#### 5.6.4 Safe Re-Polishing Policy
- `interview-pipe polish` skips blocks where `polished/block_NNN.md` exists, is non-empty, AND has matching `prompt_hash`.
- `interview-pipe polish --repolish-stale` regenerates only blocks whose `prompt_hash` changed **AND** that do **not** yet have a human-reviewed file in `review/block_NNN_final.md` (unless explicitly overridden with `--block NNN`).

---

### 5.7 Stage 4: Side-by-Side Review & Feedback Loop

Rather than forcing `meld` to diff raw timestamped lines against Markdown paragraphs, Stage 4 provides a purpose-built local review workflow:

1. **`interview-pipe review-pack`**:
   - Initializes `review/block_NNN_final.md` from `polished/block_NNN.md` **only if it does not already exist** (never overwrites human edits).
   - Generates a self-contained static HTML page `review/block_NNN_review.html` containing:
     - Top QA banner (word ratio, dropped-year warnings, `[?]` count, dual-ASR disagreement count).
     - Two-column layout: **Left = Raw ASR utterances** (with speaker tags, clickable `[MM:SS]` audio buttons, and highlighted secondary ASR diffs where present) | **Right = Polished Markdown** (with highlighted `[?]` tokens and clickable `<!-- MM:SS -->` audio buttons).
     - Embedded HTML5 `<audio>` player pointing to `../audio/master_16k.wav` — clicking any timestamp seeks directly to `t - 1.5 s` and plays immediately!
   - Optional secondary diff helper: writes a paragraph-normalized, timestamp-stripped `work/block_NNN_raw_clean.txt` if the user still wants to compare in `meld` or VS Code.
2. **Feedback Loop Protocol:**
   - Review blocks in order (`block_000`, `block_001`, ...), editing `review/block_NNN_final.md` in VS Code / any Markdown editor while using `block_NNN_review.html` for audio spot-checks.
   - After every 2–3 reviewed blocks:
     - Add misheard names/places/employers + their ASR mishearings to `prompts/glossary.yaml`.
     - Add recurring voice/grammar preferences (max 8 total) to `prompts/few_shot.yaml`.
     - Run `interview-pipe polish --repolish-stale` to apply improvements to all **remaining unreviewed** blocks automatically.
   - Mark reviewed blocks as approved (or track status in `manifest.json` via `interview-pipe approve block_000`).

---

### 5.8 Stage 5: Validation & Final Export

Command: `interview-pipe export [--allow-unresolved] [--format md,docx]`

1. **Completeness Check:** Verify every block `000..N` from `blocks/` has a corresponding non-empty `review/block_NNN_final.md`. Abort with missing-block list if any gap exists.
2. **Unresolved Marker Check:** Scan all `review/block_*_final.md` for `[?]`. List exact block + line numbers + nearest `<!-- MM:SS -->` timestamp. Abort unless `--allow-unresolved` is explicitly passed.
3. **Clean Assembly:**
   - Normalize line endings (`\n`), ensure exactly one blank line (`\n\n`) between blocks so paragraphs never fuse.
   - Produce two outputs:
     - `exports/livshistorie_samlet.md`: Strips `<!-- MM:SS -->` HTML comments for clean reading/printing.
     - `exports/livshistorie_arkiv.md`: Keeps `[MM:SS]` timestamps and full provenance header (recording date, source SHA-256, model versions).
   - Optional `pandoc` pass to generate `.docx` or `.pdf` for sharing with family.

---

## 6. Configuration & CLI Specification

### 6.1 `config.yaml` Schema

```yaml
project:
  name: "Fars livshistorie"
  language: "da"
  workspace_dir: "~/dad-interview"

audio:
  source_file: "audio/original/interview.mp3"
  stereo_speaker_split: false
  highpass_hz: 80
  loudnorm_target_i: -16.0

vad:
  min_speech_duration_ms: 250
  min_silence_duration_ms: 450
  speech_pad_ms: 200
  target_min_utterance_s: 8.0
  max_utterance_s: 28.0

diarization:
  enabled: true
  model: "pyannote/speaker-diarization-3.1"
  num_speakers: 2
  speaker_map:
    SPEAKER_00: "Far"
    SPEAKER_01: "Interviewer"

asr:
  primary:
    model: "danish-foundation-models/edda-v0.2-duo"
    dtype: "float16"
    device: "cuda"
    use_prev_prompt: true
    max_prompt_gap_ms: 3000
  secondary:
    enabled: false
    backend: "gguf" # gguf | onnx | nemo
    model: "KlangAI/pianissimo-da-gguf"
    disagreement_threshold: 0.85

blocks:
  target_min_words: 450
  target_max_words: 650
  hard_max_words: 750
  preferred_pause_ms: 1500

llm:
  base_url: "http://localhost:8080/v1" # llama-server (or http://localhost:11434/v1 for Ollama)
  model: "munin-qwen3.5-9B.Q5_K_M.gguf"
  temperature: 0.18
  top_p: 0.9
  num_ctx: 16384
  max_tokens: 4096
  disable_thinking: true
  timeout_s: 180
  max_retries: 3
  auto_unload_ollama_before_asr: true

qa:
  min_word_ratio: 0.68
  max_word_ratio: 1.15
  check_years: true
```

### 6.2 CLI Commands

| Command | Purpose |
|---|---|
| `interview-pipe init <dir>` | Scaffold workspace folders, `.gitignore`, example config & prompts |
| `interview-pipe preflight --stage <asr\|polish>` | Validate binaries, SHA-256, CUDA/VRAM headroom, and backend reachability |
| `interview-pipe preprocess [--pilot-seconds 300]` | Normalize master WAV + run Silero VAD (`work/vad_utterances.jsonl`) |
| `interview-pipe diarize` | Run optional speaker diarization (`work/diarized_utterances.jsonl`) |
| `interview-pipe transcribe [--dual]` | Run `edda-v0.2-duo` (+ optional `pianissimo-da`) and build semantic blocks |
| `interview-pipe polish [--repolish-stale] [--block NNN]` | Run `munin-qwen3.5-9B` + automated QA guardrails |
| `interview-pipe review-pack` | Initialize missing `review/*_final.md` and generate HTML audio-jump review pages |
| `interview-pipe status` | Print per-block table (ASR warnings, QA flags, `[?]` count, review state, staleness) |
| `interview-pipe export [--allow-unresolved] [--docx]` | Validate completeness & assemble final reader + archival outputs |

---

## 7. Verification & Acceptance Criteria (5-Minute Pilot Protocol)

Before processing a full multi-hour interview, validate the implementation on a **5-minute pilot slice** (`--pilot-seconds 300`):

1. **VAD Integrity:** Every utterance in `work/vad_utterances.jsonl` satisfies `duration_ms <= 28000` and manual spot-check confirms no mid-word clipping at utterance edges.
2. **Edda ASR Correctness:** `asr/edda_utterances.jsonl` has non-empty Danish text for every speech utterance, zero empty files, and peak GPU VRAM stays `< 8.5 GB` on RTX 3080.
3. **VRAM Isolation:** Switching from Stage 2 -> Stage 3 -> Stage 2 re-run succeeds without CUDA OOM; `preflight` properly detects/unloads any lingering Ollama process.
4. **LLM Stability:** `munin-qwen3.5-9B` runs at `num_ctx=16384` with zero `<think>` leakage, zero truncation, and all pilot blocks pass QA guardrails (`word_ratio` within `[0.68, 1.15]`, zero dropped years).
5. **Review & Audio Jump:** Opening `review/block_000_review.html` in Firefox/Chromium on Linux Mint plays `master_16k.wav` and seeks accurately (`±1.5 s`) when clicking any timestamp anchor.
6. **Overwrite Protection:** Re-running `polish --repolish-stale` after editing `review/block_000_final.md` leaves `block_000_final.md` byte-for-byte untouched.
7. **Export Guardrail:** `interview-pipe export` refuses to build if any `[?]` remains or a block is missing, and succeeds cleanly once resolved.

---

## 8. Risk Register & Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| `edda-v0.2-duo` custom code breaks on newer `transformers` | Medium | Pin `transformers` to tested `4.57.*` or `5.10.*` in `pyproject.toml`; add unit smoke test against a 5 s fixture WAV. |
| `munin-qwen3.5-9B` flattens dad's dialect or over-formalizes | Medium | Low temperature (`0.15–0.20`), explicit voice-preservation rules + 3–8 real few-shot examples harvested from Block 0–2. |
| `munin-qwen3.5-9B` drops a sentence or summarizes a long block | Medium | Keep blocks compact (`450–650 words`), run automated word-ratio + year-retention QA checks, surface alerts in HTML review UI. |
| Qwen3.5 thinking mode activates and burns context or leaks `<think>` | Medium | Disable via `--reasoning-budget 0` / `think: false` / `enable_thinking: false` AND strip/warn defensively in `polish.py`. |
| RTX 3080 12 GB OOM from desktop + Q6_K + large KV cache | Low–Medium | Default to `Q5_K_M` (6.7 GB) + Q8_0 KV cache at `num_ctx=16384`; document fallback to `Q4_K_M` (5.9 GB) or `num_ctx=8192`. |
| Accidental commit or loss of irreplaceable family recordings | High impact | Never modify `audio/original/`; generate strict `.gitignore` in `init`; recommend encrypted local backup of `audio/original/` + `review/`. |
