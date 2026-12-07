#!/usr/bin/env bash
# start-desktop-vulkan.sh — MoE Stream on Desktop Linux with Discrete Vulkan GPUs (NVIDIA/AMD)
# Usage:
#   ./start-desktop-vulkan.sh [/path/to/model.gguf] [port] [moe_cache_mib] [ctx_size]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN="${LLAMA_SERVER_BIN:-llama-server}"

# Fallback to local build path if available
if [ ! -x "$(command -v "$BIN" || true)" ] && [ -x "$SCRIPT_DIR/../build/bin/llama-server" ]; then
    BIN="$SCRIPT_DIR/../build/bin/llama-server"
elif [ ! -x "$(command -v "$BIN" || true)" ] && [ -x "/home/fer/Descargas/MODELOS/llama-custom/llama.cpp-moe-vulkan/build-vulkan/bin/llama-server" ]; then
    BIN="/home/fer/Descargas/MODELOS/llama-custom/llama.cpp-moe-vulkan/build-vulkan/bin/llama-server"
fi

MODEL="${1:-/home/fer/Descargas/Qwen4-35B-A3B-Heretic-Q4_K_M.gguf}"
PORT="${2:-8081}"
CACHE_MIB="${3:-2400}"
CTX_SIZE="${4:-16384}"

# Hardware-tailored tuning for Desktop PC (e.g. Core i5-6500 + RTX 3050 6GB)
export LLAMA_PREAD_THREADS="${LLAMA_PREAD_THREADS:-4}" # Physical CPU cores for concurrent NVMe pread
export LLAMA_STREAM_ROWS=1                             # Zero-resident streaming of PLE/Engram embedding tables
export LLAMA_MOE_PREFILL_PROTECT=1                     # Protect hot decode experts from prompt prefill evictions
export LLAMA_MOE_CRF_HALF_LIFE=64                      # Calibrated LRU retention decay for 256-expert models
export GGML_VK_PRERECORD=1                             # Vulkan command buffer prerecording
# NOTE: GGML_VK_TOPK_MOE_WAVE64 is omitted for NVIDIA (32-thread warps)

echo "=========================================================="
echo "Starting llama-server MoE Stream on Desktop PC (Vulkan)"
echo "Binary:       $BIN"
echo "Model:        $MODEL"
echo "Device:       Vulkan GPU (e.g. NVIDIA RTX 3050 - ~5.8 GiB VRAM)"
echo "CPU Threads:  $LLAMA_PREAD_THREADS"
echo "MoE Cache:    ${CACHE_MIB} MiB VRAM"
echo "Context:      ${CTX_SIZE} (KV: q4_0 FlashAttention)"
echo "HTTP Port:    ${PORT}"
echo "=========================================================="

exec "$BIN" \
  -m "$MODEL" \
  -ngl 999 \
  -fit off \
  --moe-stream \
  --moe-cache-mib "$CACHE_MIB" \
  -c "$CTX_SIZE" \
  -np 1 \
  -fa on \
  -ctk q4_0 \
  -ctv q4_0 \
  -t "$LLAMA_PREAD_THREADS" \
  --host 0.0.0.0 \
  --port "$PORT" \
  --temp 0.6 \
  --top-p 0.95 \
  --top-k 20
