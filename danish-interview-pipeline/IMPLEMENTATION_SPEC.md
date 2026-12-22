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
2. Verify source audio exists in `audio/original/` and record/verify its SHA-256 in `manifest.json` (also re-verified immediately before `preprocess` touches working WAVs).
3. Query `nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits`.
4. If `--stage asr`: whenever `llm.auto_unload_ollama_before_asr: true`, **always** query local Ollama's `GET /api/ps` and unload any resident model (`keep_alive: 0`) even if free VRAM appears above `8000 MiB` (prevents partially offloaded models from persisting). Then independently re-query `nvidia-smi` and fail loudly if free VRAM `< 8000 MiB`.
5. If `--stage polish`: validate that `llm.base_url` / `llm.ollama_base_url` are **loopback-only** (`localhost`, `127.0.0.1`, `::1`, no credentials), bypass HTTP proxies, reject all HTTP redirects, and ping `/models` (`llama-server`) or `/api/tags` (`is_ollama: true`).

---

### 5.2 Stage 1: Audio Preprocessing & VAD Utterance Segmentation

#### 5.2.1 Audio Normalization
First verify source SHA-256 against `manifest.json`, then convert `audio/original/<input>` into `audio/master_16k.wav`:
```bash
ffmpeg -y -i audio/original/interview.mp3 \
  -vn -ac 1 -ar 16000 \
  -af "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11" \
  -c:a pcm_s16le audio/master_16k.wav
```
- **Dual-track mode (`stereo_speaker_split: true`):** Extract `master_ch0_16k.wav` and `master_ch1_16k.wav` independently **and** retain the mixed `master_16k.wav` for timeline-aligned HTML review playback. Run Silero VAD per channel, record `audio_channel` (`0`/`1`) and mapped speaker label on each utterance, and have both ASR backends slice the corresponding channel WAV.
- **Pilot mode (`--pilot-seconds 300`):** Always run the pilot in a **separate workspace** (e.g., `~/dad-interview-pilot`) so pilot `utt_id`s and `block_000_final.md` can never mix with the full recording run.

#### 5.2.2 Silero VAD Segmentation
Run Silero VAD on CPU to produce speech segments:
- Parameters (validated at config load time in `config.yaml`):
  - `min_speech_duration_ms: 250`
  - `min_silence_duration_ms: 450` (splits cleanly on natural breath pauses)
  - `speech_pad_ms: 200` (prevents clipping word onsets/tails)
  - `target_min_utterance_s: 8.0` (`>= 0.0` and `<= max_utterance_s`)
  - `max_utterance_s: 28.0` (validated in `[0.2, 28.0]`: `>= 200 ms` RMS analysis frame and strictly below Whisper's 30 s window)
- **Fallback for uninterrupted monologues > 28 s:** Locate the lowest-energy RMS frame in the `[18 s, 27 s]` window and split there, marking `forced_split: true`.
- **Preprocess Fingerprint:** Record SHA-256 of normalized WAV(s), VAD settings, `pilot_seconds`, and stereo settings in `manifest.stages["preprocess"]["fingerprint"]`.

#### 5.2.3 Output Schema (`work/vad_utterances.jsonl`)
One JSON object per line:
```json
{
  "utt_id": "utt_00001",
  "start_ms": 1420,
  "end_ms": 19860,
  "duration_ms": 18440,
  "gap_before_ms": 1420,
  "forced_split": false,
  "audio_channel": null
}
```

---

### 5.3 Stage 1.5 (Optional): Speaker Diarization

- Enabled via `diarization.enabled: true` in `config.yaml` (requires optional `pyannote.audio>=3.3,<4.0` extra; 4.x uses a different API).
- Runs `pyannote/speaker-diarization-3.1` on `audio/master_16k.wav` and records `manifest.stages["diarize"]["preprocess_fingerprint"]` so stale diarization output is rejected after re-preprocessing.
- Aligns speaker turns to each VAD utterance: if a VAD utterance spans a speaker turn (`overlap_ratio < 0.80`), **partition the entire original `[start_ms, end_ms]` span contiguously** (filling leading/trailing/interior gaps via midpoint splits and absorbing `< 250 ms` slivers into neighbors) so zero VAD audio is dropped.
- Maps raw IDs (`SPEAKER_00`, `SPEAKER_01`) to human-readable labels via `config.yaml` (`preview-speakers` shows representative timestamps).
- **Input Selection Rule for Stage 2:** When `diarization.enabled: true` and `stereo_speaker_split: false`, Stage 2 requires `work/diarized_utterances.jsonl` matching the current `preprocess_fingerprint`. When diarization is disabled or stereo split is enabled, Stage 2 always reads `work/vad_utterances.jsonl`.

---

### 5.4 Stage 2: Local Danish ASR

#### 5.4.1 Primary ASR: `danish-foundation-models/edda-v0.2-duo`
Do **not** rely on `pipeline(..., return_timestamps=True)` or pass >30 s audio. Load both model and processor from a **pinned 40-char commit SHA** (`asr.primary.revision`, or a vetted local directory with `local_files_only: true`) because `trust_remote_code=True` executes repository Python code:
```python
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
import torch

model_ref = "danish-foundation-models/edda-v0.2-duo"
rev = "6fc9516433a9e8b28910419063e7f352d56aa2ad"
processor = AutoProcessor.from_pretrained(model_ref, revision=rev, local_files_only=False)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    model_ref, revision=rev, trust_remote_code=True, torch_dtype=torch.float16, local_files_only=False
).to("cuda")
```
Before loading Edda for pending utterances, run the GPU preflight (`ensure_asr_gpu_ready`: unload Ollama + verify free VRAM). Runs that reuse 100% cached transcripts skip model loading and GPU checks.

For each utterance:
1. Slice `[start_sample:end_sample]` directly from the utterance's source channel WAV (`master_ch{c}_16k.wav` in stereo mode, else `master_16k.wav`) for both initial decoding and repetition retries.
2. **Fingerprint-Validated Resumption:** Compute `asr_fingerprint` from channel WAV SHA-256, `audio_channel`, `start_ms`, `end_ms`, `speaker`, `model`, `revision`, `dtype`, `language`, and effective `prev_prompt`. Recover cleanly from a single torn trailing JSONL row (raising on mid-file corruption), and rewrite `asr/edda_utterances.jsonl` whenever upstream audio/bounds/settings/prompts invalidate cached entries.
3. **Previous-text context conditioning (`prompt`):** Pass previous utterance text only when `same_speaker == True`, `gap_before_ms <= 3000`, and no `repetition_detected` warning occurred.
4. **Repetition-loop detector:** On 3+ consecutive repeated n-grams (3–8 words), retry once with empty prompt and trimmed silence edges; record `repetition_detected` if it persists.
5. Persist `model`, `model_revision`, and `asr_fingerprint` on each completed utterance row in `asr/edda_utterances.jsonl`.

#### 5.4.2 Optional Secondary ASR: `KlangAI/pianissimo-da` (Dual-Reference Mode)
Because `Pianissimo-da` uses a completely different architecture (600M FastConformer-TDT trained on ~70,000 h Danish, vs. Edda's Whisper Seq2Seq ensemble), combining them provides strong cross-architecture error detection.

Supported backends (`asr.secondary.backend`), all slicing each utterance's source channel WAV:
1. **`gguf`:** `transcribe-cli` from `transcribe.cpp` with `pianissimo-da-Q8_0.gguf` (740 MB).
2. **`onnx`:** `onnx-asr` with `KlangAI/pianissimo-da-onnx` (`int8`, 684 MB, CPU).
3. **`nemo`:** `nemo_toolkit[asr]` (separate venv) injecting canonical terms from `prompts/glossary.yaml` into `boosting_tree.key_phrases_list`.

**Disagreement Alignment (`asr/merged_utterances.jsonl`):**
- Always refreshed from current `edda_utterances.jsonl` (linking `edda_sha256` in `manifest.stages["asr_merged"]`); when secondary ASR is disabled, secondary fields remain `null` and no stale dual hypotheses leak through.
- When enabled, stamps actual `secondary_model`, `secondary_backend`, `secondary_text`, and `agreement_score` (`0.0–1.0`). Only utterances with `agreement_score < 0.85` are annotated with `[ALT: ...]` in Stage 3.

---

### 5.5 Stage 2.5: Pause-Aware Semantic Block Assembly

Group consecutive utterances into LLM editing blocks (`blocks/block_NNN.json`):
- **Source selection:** Reads `asr/merged_utterances.jsonl` when its `edda_sha256` matches current `asr/edda_utterances.jsonl`; otherwise reads `asr/edda_utterances.jsonl`.
- **Target size:** `450–650 words` (~3–4 minutes), hard cap `750 words`, split at longest silence pauses + speaker changes + terminal punctuation.
- **Content Identity & Rebuild Guard:** Compute deterministic `content_hash` per block and store `block_count`, `block_ids`, and `block_hashes` in `manifest.stages["blocks"]`. Rebuilding blocks with changed hashes after review/approval has begun fails unless `--force-rebuild` is explicitly passed (and never deletes human-edited `review/*_final.md`, while clearing invalidated approvals).

---

### 5.6 Stage 3: Local LLM Polishing (`munin-qwen3.5-9B`) & QA Guardrails

#### 5.6.1 Loopback-Only Local LLM Client
- **`llama-server` (Recommended):** Loopback OpenAI-compatible `http://127.0.0.1:8080/v1/chat/completions` with `chat_template_kwargs: {"enable_thinking": false}`, `--ctx-size 16384`, `--reasoning-budget 0`.
- **Ollama (`is_ollama: true`):** Uses Ollama's native loopback endpoint `http://127.0.0.1:11434/api/chat` so `options.num_ctx: 16384` and `think: false` actually take effect per request (Ollama's `/v1/chat/completions` ignores `options.num_ctx`).
- **Transport Safety:** Loopback-only validation (`localhost` / `127.0.0.1` / `::1`, no embedded credentials), proxy bypass (`ProxyHandler({})`), and redirect rejection.
- **Truncation Rejection:** Reject HTTP 200 responses with `finish_reason: "length"` (OpenAI-compat) or `done_reason: "length"` (Ollama) before saving so incomplete blocks can never silently pass QA.
- **Defensive sanitization:** Strip any leaked `<think>...</think>` block and set `thinking_leaked: true`.

#### 5.6.2 Prompt, Effective Request Hash & Draft Hash
- Combines `prompts/system_danish.txt`, structured `prompts/glossary.yaml`, and up to 8 `prompts/few_shot.yaml` examples into `prompt_hash`.
- Computes `request_hash` over `prompt_hash`, `block.content_hash`, the **rendered user prompt** (capturing `prev_context`, `disagreement_threshold`, and `[ALT: ...]` hints), and LLM generation settings (`model`, `temperature`, `top_p`, `num_ctx`, `max_tokens`, `disable_thinking`, `is_ollama`). Both `polish --repolish-stale` and `status` share this exact helper.
- Records non-empty `draft_sha256` and per-block ASR provenance in `polished/block_NNN.qa.json`; normal resume skips a block only when both `.md` and `.qa.json` exist, `block_content_hash` matches, and `draft_sha256` matches the saved file, and re-evaluates QA under the current `qa:` thresholds.

#### 5.6.3 Automated QA Guardrails (`polished/block_NNN.qa.json`)
| Check | Rule / Threshold | Action on Violation |
|---|---|---|
| **Word-Count Ratio** | `spoken_polished_words / raw_words` in `[0.68, 1.15]` (excluding HTML comments & Markdown speaker labels) | Flag `possible_omission` / `possible_hallucination` |
| **Year & Number Retention** | 4-digit years (`18xx|19xx|20xx`) from raw ASR present in polished output | Flag `dropped_year` |
| **Repetition Loop** | Any 5+ word n-gram repeated `>= 3` times consecutively | Flag `llm_repetition_loop`; auto-retry once with `frequency_penalty: 0.2` |
| **Per-Paragraph & Bounded Anchors** | Every non-empty paragraph must contain a `<!-- MM:SS -->` anchor within `[block.start_ms, block.end_ms]` | Flag `missing_anchors` / `invalid_anchor_timestamp` |
| **Context Bleed** | Strips raw `[MM:SS] Speaker:` and Markdown `<!-- MM:SS --> **Speaker:**` prefixes (preserving plain narrative colons) and checks the opening polished sentence against **all** sentences in `<previous_context>` | Flag `context_bleed` |

#### 5.6.4 Safe Re-Polishing & Seed Tracking
- `review-pack` validates `qa.draft_sha256` and records each seeded copy's hash plus generation provenance in `manifest.review_seeds[block_id]`.
- `interview-pipe polish --repolish-stale` skips any block that is approved or whose `review/block_NNN_final.md` differs from its recorded `seed_sha256` (human-edited). For untouched seeded drafts whose `request_hash` changed, it regenerates the draft and refreshes `review/block_NNN_final.md` (re-checking approval and updating `seed_sha256` + provenance inside ONE locked manifest transaction).

---

### 5.7 Stage 4: Side-by-Side Review & Feedback Loop

1. **`interview-pipe review-pack`**:
   - Verifies `polished/block_NNN.qa.json` exists, matches `blocks/block_NNN.json`'s `content_hash`, and matches the draft's `draft_sha256`.
   - Seeds missing `review/block_NNN_final.md` (recording `seed_sha256` and generation provenance) and refreshes untouched seeds under the manifest lock; never overwrites human edits or approvals.
   - Generates an offline static HTML page `review/block_NNN_review.html` with a strict **Content-Security-Policy** (`default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src 'self';`), escaped text, validated seekable `<audio>` jump links (`t - 1.5 s`), and out-of-range timestamps rendered as non-clickable warning badges.
2. **Feedback Loop:** Edit `review/block_NNN_final.md`, refine `glossary.yaml` / `few_shot.yaml`, run `interview-pipe polish --repolish-stale` to update unedited remaining drafts, and explicitly run `interview-pipe approve <block_id>` (or `--all`) when finished.

---

### 5.8 Stage 5: Validation & Final Export

Command: `interview-pipe export [--allow-unresolved] [--docx]`

1. **Contiguous Completeness Check:** Verify the full expected sequence `block_000 .. block_{block_count-1}` from `manifest.stages["blocks"]` (catching missing middle **and** trailing blocks), verifying each block JSON's `content_hash` and non-empty `review/block_NNN_final.md`.
2. **Explicit Approval Check:** Require `manifest.approved_blocks[block_id] == block.content_hash` for every block. `--allow-unresolved` waives **only** `[?]` markers, never missing blocks or approvals.
3. **Unresolved Marker Check:** Scan all `review/block_*_final.md` for `[?]` with block, line, and nearest timestamp.
4. **Offline DOCX Safety:** Before running `pandoc`, reject any external remote resource URLs (`http(s)://`, `ftp://`, `//`) in Markdown images or raw HTML tags, and invoke `pandoc --from=markdown-raw_html`.
5. **Provenance & Clean Assembly:**
   - Produce `exports/livshistorie_samlet.md` (strips `<!-- MM:SS -->` comments) and optional `.docx` via `pandoc`.
   - Produce `exports/livshistorie_arkiv.md` with **YAML-serialized** front matter (`yaml.safe_dump`) using the provenance snapshotted with each final/seed in `manifest.review_seeds` (so later draft re-polishes never relabel preserved finals).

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
    revision: "6fc9516433a9e8b28910419063e7f352d56aa2ad"
    local_files_only: false
    dtype: "float16"
    device: "cuda"
    use_prev_prompt: true
    max_prompt_gap_ms: 3000
    repetition_trim_ms: 200
  secondary:
    enabled: false
    backend: "gguf" # gguf | onnx | nemo
    model: "" # Empty = backend default (override to pin another repo/file)
    gguf_path: ""
    disagreement_threshold: 0.85

blocks:
  target_min_words: 450
  target_max_words: 650
  hard_max_words: 750
  preferred_pause_ms: 1500

llm:
  # Default: loopback llama-server OpenAI-compatible endpoint.
  # For Ollama, set is_ollama: true to use native /api/chat at ollama_base_url (so num_ctx and think: false apply).
  base_url: "http://127.0.0.1:8080/v1"
  model: "munin-qwen3.5-9B.Q5_K_M.gguf"
  temperature: 0.18
  top_p: 0.9
  num_ctx: 16384
  max_tokens: 4096
  disable_thinking: true
  is_ollama: false
  timeout_s: 180
  max_retries: 3
  auto_unload_ollama_before_asr: true
  ollama_base_url: "http://127.0.0.1:11434"

qa:
  min_word_ratio: 0.68
  max_word_ratio: 1.15
  check_years: true
  check_context_bleed: true
```

### 6.2 CLI Commands

| Command | Purpose |
|---|---|
| `interview-pipe init <dir>` | Scaffold workspace folders, append required `.gitignore` rules, copy packaged templates |
| `interview-pipe preflight --stage <asr\|polish>` | Validate binaries, SHA-256, CUDA/VRAM headroom, and loopback backend reachability |
| `interview-pipe preprocess [--pilot-seconds 300] [--force-reprocess]` | Stage normalization + Silero VAD, invalidate dependent stages before publishing |
| `interview-pipe diarize` | Run optional `pyannote.audio <4.0` diarization with GPU preflight and settings fingerprint |
| `interview-pipe transcribe [--dual] [--force-rebuild]` | Run pinned `edda-v0.2-duo` (+ optional `pianissimo-da`) and build semantic blocks |
| `interview-pipe polish [--repolish-stale] [--block block_NNN\|NNN]` | Run local `munin-qwen3.5-9B` + automated QA guardrails |
| `interview-pipe review-pack` | Seed/refresh untouched `review/*_final.md` and generate offline CSP HTML review pages |
| `interview-pipe approve [<block_id>\|--all]` | Validate all targets first and atomically commit hash-bound approvals |
| `interview-pipe status` | Print per-block table (QA, effective request-hash staleness, `[?]` count, approval state) |
| `interview-pipe export [--allow-unresolved] [--docx]` | Validate contiguous blocks, approvals, external URLs & assemble reader/archival outputs |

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
