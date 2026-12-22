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

*(If you want Stage 1.5 speaker diarization with `pyannote/speaker-diarization-3.1`, also install the optional 3.x extra and export `HF_TOKEN` once to download the gated model:)*

```bash
pip install -e ".[diarize]"
export HF_TOKEN=hf_...
```

### 2. Run the 5-Minute Pilot in a Separate Workspace

Keep recordings and transcripts **outside Git**, and always run the 5-minute pilot in its **own** workspace so pilot artifacts never collide with the full run:

```bash
interview-pipe init ~/dad-interview-pilot
cp /path/to/recording.mp3 ~/dad-interview-pilot/audio/original/interview.mp3
```

Edit `~/dad-interview-pilot/config.yaml` and `~/dad-interview-pilot/prompts/glossary.yaml` with real names, towns, and workplaces. (If you skipped installing `.[diarize]`, set `diarization.enabled: false` in `config.yaml`.)

```bash
cd ~/dad-interview-pilot

# Stage 0 + 1: Check ffmpeg/GPU/SHA-256, unload Ollama, normalize audio, run Silero VAD (<= 28 s)
interview-pipe preflight --stage asr
interview-pipe preprocess --pilot-seconds 300

# Stage 1.5 (optional – skip if diarization.enabled: false or stereo_speaker_split: true)
interview-pipe diarize
interview-pipe preview-speakers

# Stage 2: Transcribe with pinned edda-v0.2-duo (optional: --dual for pianissimo-da cross-check)
interview-pipe transcribe
```

For the full recording, initialize a fresh workspace (`interview-pipe init ~/dad-interview`) and run `preprocess` without `--pilot-seconds`.

The `transcribe` process runs GPU preflight (unloading any resident Ollama model first) before loading `edda-v0.2-duo` from the pinned 40-char commit SHA (`asr.primary.revision`), and exits cleanly after finishing so PyTorch releases all GPU VRAM before Stage 3. After downloading the model snapshot once, set `asr.primary.local_files_only: true` to enforce offline-only ASR loading.

### 3. Start Local LLM (`munin-qwen3.5-9B` GGUF) & Polish

Only **loopback** URLs (`localhost`, `127.0.0.1`, `::1`) are accepted; HTTP proxies and redirects are disabled so private transcripts never leave your machine.

**Option A — `llama.cpp` (Recommended):**

```bash
# In another terminal:
./scripts/start_llama_server.sh
```

**Option B — Ollama (native `/api/chat` with `num_ctx: 16384` and `think: false`):**

```bash
ollama pull hf.co/mradermacher/munin-qwen3.5-9B-GGUF:Q5_K_M
```

In `config.yaml`, set:

```yaml
llm:
  is_ollama: true
  model: "hf.co/mradermacher/munin-qwen3.5-9B-GGUF:Q5_K_M"
  ollama_base_url: "http://127.0.0.1:11434"
```

Run polishing and QA guardrails (truncated `finish_reason: length` / `done_reason: length` responses are rejected before saving):

```bash
interview-pipe preflight --stage polish
interview-pipe polish
interview-pipe status
```

### 4. Review, Refine Glossary/Few-Shot & Export

```bash
# Seed/refresh untouched review/*_final.md + build offline CSP-locked HTML review pages
interview-pipe review-pack
```

Open `review/block_000_review.html` in Firefox or Chromium. Clicking any validated `[MM:SS]` timestamp jumps the embedded audio player to `t - 1.5 s` and plays immediately. Edit `review/block_000_final.md` in VS Code or any Markdown editor.

After every 2–3 blocks:

1. Append newly discovered proper names / mishearings to `prompts/glossary.yaml`.
2. Add recurring voice/grammar habits (max 8 total) to `prompts/few_shot.yaml`.
3. Re-polish remaining **unedited / unapproved** blocks whose effective request hash changed (untouched seeded `review/*_final.md` copies are refreshed automatically; human-edited or approved files are never overwritten):
   ```bash
   interview-pipe polish --repolish-stale
   ```
4. Explicitly approve each reviewed block (bound to its `content_hash`):
   ```bash
   interview-pipe approve block_000
   # or after reviewing everything:
   interview-pipe approve --all
   ```

When all contiguous blocks are reviewed, explicitly approved, and `[?]` markers are resolved:

```bash
interview-pipe export --docx
```

*(`--allow-unresolved` waives only `[?]` marker checks — it never waives missing blocks or missing approvals.)*

Outputs are written to `exports/livshistorie_samlet.md` (clean reader edition), `exports/livshistorie_arkiv.md` (YAML-serialized provenance + per-block actual model IDs + visible `[MM:SS]` timestamps), and optionally `exports/livshistorie_samlet.docx` (via `pandoc`).

## VRAM Notes (RTX 3080 — 12 GB)

- Linux Mint desktop uses ~0.4–1.0 GB VRAM, leaving ~11 GB usable.
- `edda-v0.2-duo` (fp16) uses ~5.5–7.0 GB VRAM.
- `munin-qwen3.5-9B` `Q5_K_M` (6.7 GB) + Q8_0 KV cache at `num_ctx=16384` uses ~8.2–9.5 GB VRAM.
- If you hit OOM during Stage 3, override `HF_FILE=munin-qwen3.5-9B.Q4_K_M.gguf` or `CTX_SIZE=8192`.
- `preflight --stage asr` and `transcribe` always check for resident Ollama models when `llm.auto_unload_ollama_before_asr: true` and verify free VRAM independently afterwards.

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
