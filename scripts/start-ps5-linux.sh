#!/usr/bin/env bash
# start-ps5-linux.sh — High-throughput MoE Stream on PS5 Linux (RDNA2 Oberon APU + Zen 2)
# Usage:
#   ./start-ps5-linux.sh [/path/to/model.gguf] [port] [moe_cache_mib] [ctx_size]
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BIN="${LLAMA_SERVER_BIN:-llama-server}"

# Fallback to local build path if available
if [ ! -x "$(command -v "$BIN" || true)" ] && [ -x "$SCRIPT_DIR/../build/bin/llama-server" ]; then
    BIN="$SCRIPT_DIR/../build/bin/llama-server"
elif [ ! -x "$(command -v "$BIN" || true)" ] && [ -x "$HOME/llama.cpp-moe-stream/build/bin/llama-server" ]; then
    BIN="$HOME/llama.cpp-moe-stream/build/bin/llama-server"
fi

MODEL="${1:-$HOME/Qwen4-35B-A3B-Heretic-Q4_K_M.gguf}"
PORT="${2:-8081}"
CACHE_MIB="${3:-8192}"
CTX_SIZE="${4:-32768}"

# Hardware-tailored tuning for AMD Zen 2 + RDNA2 Oberon (40 CUs, unified 14.4 GiB GDDR6)
export LLAMA_PREAD_THREADS=8           # Saturate NVMe I/O across all 8 Zen 2 physical cores
export LLAMA_STREAM_ROWS=1             # Zero-resident streaming of PLE/Engram embedding tables (Qwen4/DeepSeek)
export LLAMA_MOE_PREFILL_PROTECT=1     # Protect hot decode experts from prompt prefill evictions
export LLAMA_MOE_CRF_HALF_LIFE=64      # Calibrated LRU retention decay for 256-expert models
export GGML_VK_TOPK_MOE_WIDE=1         # Wide 512-lane top-K shader for MoE router
export GGML_VK_TOPK_MOE_WAVE64=1       # Wave64 SIMD execution for AMD RDNA2
export GGML_VK_PRERECORD=1             # Vulkan command buffer prerecording

echo "=========================================================="
echo "Starting llama-server MoE Stream on PS5 Linux (Headless)"
echo "Binary:       $BIN"
echo "Model:        $MODEL"
echo "Device:       Vulkan0 (AMD Oberon RADV GFX1013 - ~14 GiB GDDR6)"
echo "CPU Threads:  8 (AMD Zen 2)"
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
  -t 8 \
  --host 0.0.0.0 \
  --port "$PORT" \
  --temp 0.6 \
  --top-p 0.95 \
  --top-k 20
