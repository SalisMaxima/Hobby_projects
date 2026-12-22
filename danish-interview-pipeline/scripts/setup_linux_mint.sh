#!/usr/bin/env bash
set -euo pipefail

# Setup script for Linux Mint (Ubuntu LTS base)
# Hardware target: RTX 3080 (12 GB VRAM), 32 GB DDR4 RAM, Intel Core i5-13600KF

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/.venv-asr"

echo "==> Installing system dependencies (requires sudo)..."
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip ffmpeg meld pandoc curl git

echo "==> Checking NVIDIA GPU..."
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
else
  echo "WARNING: nvidia-smi not found. Install NVIDIA drivers before running GPU stages."
fi

echo "==> Creating Python venv at ${VENV_DIR}..."
python3 -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel setuptools

echo "==> Installing PyTorch with CUDA 12.4 wheels (compatible with RTX 3080 Ampere)..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

echo "==> Installing interview-pipe with ASR dependencies..."
pip install -e "${PROJECT_DIR}[asr,dev]"

echo ""
echo "==> Base setup complete!"
echo "Optional extras:"
echo "  Diarization (requires HF_TOKEN for gated pyannote 3.1):"
echo "    source ${VENV_DIR}/bin/activate && pip install -e \"${PROJECT_DIR}[diarize]\""
echo "  CPU secondary Danish ASR (KlangAI/pianissimo-da ONNX int8):"
echo "    source ${VENV_DIR}/bin/activate && pip install -e \"${PROJECT_DIR}[onnx]\""
echo ""
echo "LLM serving (Stage 3) – choose one:"
echo "  A) Recommended: llama.cpp llama-server (deterministic ctx + reasoning-budget 0):"
echo "     ${SCRIPT_DIR}/start_llama_server.sh"
echo "  B) Ollama (remember to pull a GGUF repo, NOT the safetensors repo):"
echo "     ollama pull hf.co/mradermacher/munin-qwen3.5-9B-GGUF:Q5_K_M"
