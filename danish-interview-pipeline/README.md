# Local Danish Life-Story Interview Pipeline (`interview-pipe`)

A 100% local, privacy-preserving, resumable pipeline for transcribing and polishing long-form Danish interviews, built from [`IMPLEMENTATION_SPEC.md`](./IMPLEMENTATION_SPEC.md) and tuned for:

- **OS:** Linux Mint (Ubuntu LTS base)
- **GPU:** NVIDIA RTX 3080 (12 GB VRAM)
- **RAM:** 32 GB DDR4
- **CPU:** Intel Core i5-13600KF (6 P-cores + 8 E-cores; defaults use `6` threads)

## Quick Start

### 1. Install Dependencies

```bash
chmod +x scripts/setup_linux_mint.sh scripts/start_llama_server.sh
./scripts/setup_linux_mint.sh
source .venv-asr/bin/activate
```

### 2. Initialize a Private Interview Workspace

Keep recordings and transcripts **outside Git**:

```bash
interview-pipe init ~/dad-interview
cp /path/to/recording.mp3 ~/dad-interview/audio/original/interview.mp3
```

Edit `~/dad-interview/config.yaml` and `~/dad-interview/prompts/glossary.yaml` with real names, towns, and workplaces.

### 3. Run the 5-Minute Pilot First

```bash
cd ~/dad-interview

# Stage 0 + 1: Check ffmpeg/GPU/SHA-256, normalize audio, run Silero VAD (<= 28 s utterances)
interview-pipe preflight --stage asr
interview-pipe preprocess --pilot-seconds 300

# Stage 1.5 (optional): Speaker diarization (requires HF_TOKEN once for pyannote 3.1)
# Or set diarization.enabled: false in config.yaml for single-speaker / quick tests
interview-pipe diarize
interview-pipe preview-speakers

# Stage 2: Transcribe with edda-v0.2-duo (optional: --dual for pianissimo-da cross-check)
interview-pipe transcribe
```

The `transcribe` process exits cleanly after finishing so PyTorch releases all GPU VRAM before Stage 3.

### 4. Start Local LLM (`munin-qwen3.5-9B` GGUF) & Polish

**Option A — `llama.cpp` (Recommended):**

```bash
# In another terminal:
./scripts/start_llama_server.sh
```

**Option B — Ollama (must pull a GGUF repo, not safetensors):**

```bash
ollama pull hf.co/mradermacher/munin-qwen3.5-9B-GGUF:Q5_K_M
```

Update `llm.base_url: "http://localhost:11434/v1"`, `llm.model`, and `llm.is_ollama: true` in `config.yaml` if using Ollama.

Run polishing and QA guardrails:

```bash
interview-pipe preflight --stage polish
interview-pipe polish
interview-pipe status
```

### 5. Review, Refine Glossary/Few-Shot & Export

```bash
# Create review/*_final.md (never overwrites existing edits) + HTML audio-jump viewer
interview-pipe review-pack
```

Open `review/block_000_review.html` in Firefox or Chromium. Clicking any `[MM:SS]` timestamp jumps the embedded audio player to `t - 1.5 s` and plays immediately. Edit `review/block_000_final.md` in VS Code or any Markdown editor.

After every 2–3 blocks:

1. Append newly discovered proper names / mishearings to `prompts/glossary.yaml`.
2. Add recurring voice/grammar habits (max 8 total) to `prompts/few_shot.yaml`.
3. Re-polish only remaining unreviewed blocks whose prompt hash changed:
   ```bash
   interview-pipe polish --repolish-stale
   ```
4. Mark finished blocks approved (optional tracking):
   ```bash
   interview-pipe approve block_000
   ```

When all blocks are reviewed and `[?]` markers are resolved:

```bash
interview-pipe export --docx
```

Outputs are written to `exports/livshistorie_samlet.md` (clean reader edition), `exports/livshistorie_arkiv.md` (timestamped archival edition with SHA-256 provenance), and optionally `exports/livshistorie_samlet.docx` (via `pandoc`).

## VRAM Notes (RTX 3080 — 12 GB)

- Linux Mint desktop uses ~0.4–1.0 GB VRAM, leaving ~11 GB usable.
- `edda-v0.2-duo` (fp16) uses ~5.5–7.0 GB VRAM.
- `munin-qwen3.5-9B` `Q5_K_M` (6.7 GB) + Q8_0 KV cache at `num_ctx=16384` uses ~8.2–9.5 GB VRAM.
- If you hit OOM during Stage 3, override `HF_FILE=munin-qwen3.5-9B.Q4_K_M.gguf` or `CTX_SIZE=8192`.
- Before re-running Stage 2 ASR after using Ollama, `interview-pipe preflight --stage asr` automatically unloads resident Ollama models when `llm.auto_unload_ollama_before_asr: true`.

## Dual-ASR (`KlangAI/pianissimo-da`)

Enable in `config.yaml`:

```yaml
asr:
  secondary:
    enabled: true
    backend: "gguf" # gguf (transcribe-cli) | onnx (onnx-asr CPU) | nemo (GPU + boosting_tree)
```

- `gguf`: Build `transcribe.cpp` and download `pianissimo-da-Q8_0.gguf` (740 MB) from `KlangAI/pianissimo-da-gguf`.
- `onnx`: Install `pip install -e ".[onnx]"`; runs completely on CPU (`int8`, 684 MB).
- `nemo`: Install `nemo_toolkit[asr]` in a separate venv; automatically injects `prompts/glossary.yaml` canonical entries into `boosting_tree.key_phrases_list`.

## Development & Tests

```bash
pip install -e ".[dev]"
ruff check src tests
pytest -v
```
