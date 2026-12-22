#!/usr/bin/env bash
set -euo pipefail

# Launch llama-server serving danish-foundation-models/munin-qwen3.5-9B (GGUF)
# Tuned for RTX 3080 (12 GB VRAM), 32 GB DDR4 RAM, Intel Core i5-13600KF (6 P-cores)

HF_REPO="${HF_REPO:-mradermacher/munin-qwen3.5-9B-GGUF}"
HF_FILE="${HF_FILE:-munin-qwen3.5-9B.Q5_K_M.gguf}"
LOCAL_MODEL="${LOCAL_MODEL:-}"
CTX_SIZE="${CTX_SIZE:-16384}"
PORT="${PORT:-8080}"
THREADS="${THREADS:-6}"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-llama-server}"

if ! command -v "${LLAMA_SERVER_BIN}" >/dev/null 2>&1; then
  echo "ERROR: '${LLAMA_SERVER_BIN}' not found on PATH." >&2
  echo "Build llama.cpp with CUDA (-DGGML_CUDA=ON) or set LLAMA_SERVER_BIN=/path/to/llama-server." >&2
  exit 1
fi

MODEL_ARGS=()
if [[ -n "${LOCAL_MODEL}" ]]; then
  MODEL_ARGS=(--model "${LOCAL_MODEL}")
else
  MODEL_ARGS=(--hf-repo "${HF_REPO}" --hf-file "${HF_FILE}")
fi

echo "==> Starting llama-server on http://127.0.0.1:${PORT}/v1 (ctx=${CTX_SIZE}, threads=${THREADS})..."
exec "${LLAMA_SERVER_BIN}" \
  "${MODEL_ARGS[@]}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --ctx-size "${CTX_SIZE}" \
  --n-gpu-layers 99 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --flash-attn on \
  --reasoning-budget 0 \
  --threads "${THREADS}" \
  --parallel 1
