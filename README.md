# PS5 Linux & Desktop Vulkan MoE Stream (`ps5-linux-moe-stream`)

High-performance, out-of-core **MoE (Mixture of Experts) Streaming** for `llama.cpp` on **PS5 Linux** (AMD Oberon RDNA2 APU, 14.4 GiB GDDR6) and **Standard Linux x86_64 Desktop PCs** (NVIDIA / AMD discrete Vulkan GPUs).

Based on Nicholas Tindle's `PS5LM` architecture (patches 0023–0027, upstream base commit `d2bceda`), ported and unified for standard Linux kernel environments without requiring proprietary Orbis / Prospero SDKs, hardware APR (`libSceAmpr`), or fPKG jailbreak patches.

---

## Key Architectural Insights

### Why Linux Zero-Copy Outperforms Native PS5 GameOS

1. **The GameOS APR Limitation:**
   - In native PS5 GameOS (Orbis/Prospero), hardware DMA streaming via APR (`libSceAmpr`) requires models to be mounted inside an encrypted PFS container from an installed `.pkg` title (`/user/app/PPSAXXXXX`).
   - On recent PS5 firmwares (e.g., FW 13.40) where fPKG installation patches (A53) are unavailable, models must run from loose files over single-threaded POSIX `pread()`, bottlenecking sustained generation to **~12–14 t/s**.

2. **The PS5 Linux Zero-Copy Breakthrough:**
   - On **PS5 Linux** (Ubuntu with kernel 7.x, Mesa/RADV), the AMD Oberon APU shares unified, high-bandwidth GDDR6 memory across CPU and GPU.
   - Device allocations are exposed via Vulkan as `HOST_VISIBLE | HOST_COHERENT`. The engine uses `ggml_backend_tensor_host_ptr()` to obtain direct virtual memory pointers to the GPU tensor allocations.
   - When expert misses occur, `run_parallel_preads()` dispatches concurrent reads directly into the GPU-mapped memory across all **8 Zen 2 physical cores**, completely bypassing CPU bounce buffers.
   - In addition, the Linux kernel Page Cache caches frequently visited expert slices and PLE embedding rows in RAM/Optane, achieving sub-millisecond access and sustained generation speeds of **32.37 t/s** on a 33.5 GiB model!

3. **PLE / Engram Table Row Streaming (`LLAMA_STREAM_ROWS=1`):**
   - In architectures like **Qwen4** and **DeepSeek-V4.1**, the Per-Layer Embedding (PLE) table (`per_layer_token_embd.weight`) alone takes **13.11 GiB**.
   - Standard loaders attempt to buffer the entire table in RAM, making it impossible to fit on <16 GB systems.
   - This patch marks PLE tables with `TENSOR_READ_STREAM`, reading only the exact row indices required for each token ubatch on the fly.

---

## Benchmark Results (Real Hardware Measurements)

| Platform & Hardware | Model & Format | Total Weights | Active / Resident | Prompt Eval (PP) | Sustained Generation (TG) | Cache Read Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PS5 Linux Headless**<br>AMD Oberon (RADV GFX1013, 14.4 GiB GDDR6, Zen 2 8C/16T, Optane P4800X, `-march=znver2`) | **Qwen4-35B-A3B-Heretic**<br>`Q4_K_M.gguf` | 33.53 GiB | 2.25 GiB resident<br>+ 8.0 GiB MoE cache | **106.89 t/s** | **32.37 t/s**<br>*(measured over 2,863 tokens, 10k context)* | ~0.35–0.50 ms |
| **PS5 Native GameOS**<br>(FW 13.40, loose file pread, no `.pkg`, `model_plan.cpp` footprint fix) | **Qwen4-35B-A3B-Heretic**<br>`Q4_K_M.gguf` | 33.53 GiB | 2.25 GiB resident<br>+ 7.3 GiB MoE cache | 14.11 t/s | **12.93–13.5 t/s** | ~2.01–2.94 ms |
| **Desktop PC**<br>NVIDIA RTX 3050 6 GB VRAM<br>Intel Core i5-6500 (Skylake 4C), 32 GB RAM + Optane | **Qwen3.6-35B-A3B**<br>`Q4_K_M.gguf` | 19.02 GiB | 2.13 GiB resident<br>+ 2.5 GiB MoE cache | 6.1 t/s | **13.5 t/s** | ~0.40 ms |
| **Desktop PC**<br>NVIDIA RTX 3050 6 GB VRAM<br>Intel Core i5-6500 (Skylake 4C), 32 GB RAM + Optane | **qwen3-moe.i1**<br>`Q4_K_M.gguf` | 17.28 GiB | 0.93 GiB resident<br>+ 3.2 GiB MoE cache | 11.7 t/s | **10.2 t/s** | ~0.45 ms |
| **Desktop PC**<br>NVIDIA RTX 3050 6 GB VRAM<br>Intel Core i5-6500 (Skylake 4C), 32 GB RAM + Optane | **Qwen4-35B-A3B-Heretic**<br>`Q4_K_M.gguf` | 33.53 GiB | 2.25 GiB resident<br>+ 2.4 GiB MoE cache | 3.9 t/s | **9.4 t/s** | ~0.40 ms |

---

## Prerequisites & Dependencies

### Ubuntu / Debian
```bash
sudo apt update
sudo apt install -y build-essential cmake git libvulkan-dev glslc spirv-headers libssl-dev
```

---

## Compilation Guide

### 1. Clone `llama.cpp` at base commit `d2bceda` and apply patch
```bash
git clone https://github.com/ggml-org/llama.cpp.git llama.cpp-moe-stream
cd llama.cpp-moe-stream
git checkout d2bceda3de6d61429b885f4f012bc983c6dcfd50

# Apply the unified patch
git apply /path/to/ps5-linux-moe-stream.patch
```

### 2. Build for PS5 Linux (AMD Zen 2 + Vulkan RADV)
```bash
cmake -S . -B build-zen2 \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_NATIVE=OFF \
  -DCMAKE_C_FLAGS="-march=znver2 -mtune=znver2 -O3" \
  -DCMAKE_CXX_FLAGS="-march=znver2 -mtune=znver2 -O3" \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TESTS=OFF

make -C build-zen2 -j8 llama-server llama-cli
```

### 3. Build for Desktop PC (Intel/AMD x86_64 + NVIDIA/AMD Vulkan)
```bash
cmake -S . -B build-vulkan \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_CUDA=OFF \
  -DGGML_NATIVE=OFF \
  -DCMAKE_C_FLAGS="-march=native -O3" \
  -DCMAKE_CXX_FLAGS="-march=native -O3" \
  -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TESTS=OFF

make -C build-vulkan -j$(nproc) llama-server llama-cli
```

---

## Execution Scripts

### On PS5 Linux (Headless, 8.0 GiB MoE Cache)
Run `scripts/start-ps5-linux.sh`:
```bash
./scripts/start-ps5-linux.sh /path/to/Qwen4-35B-A3B-Heretic-Q4_K_M.gguf 8081 8192 32768
```

### On Desktop PC with Discrete Vulkan GPU (e.g., RTX 3050 6 GB)
Run `scripts/start-desktop-vulkan.sh`:
```bash
./scripts/start-desktop-vulkan.sh /path/to/Qwen4-35B-A3B-Heretic-Q4_K_M.gguf 8081 2400 16384
```

---

## Environment Variable Reference

| Variable | Recommended Value | Purpose |
| :--- | :---: | :--- |
| `LLAMA_PREAD_THREADS` | `8` (PS5) / `4` (Desktop) | Number of worker threads in `parallel_pread_pool` reading NVMe ranges concurrently. |
| `LLAMA_STREAM_ROWS` | `1` | Forces on-demand row streaming for PLE embedding matrices without RAM buffering. |
| `LLAMA_MOE_PREFILL_PROTECT` | `1` | Marks prefill slots as transient, protecting active decode experts in the LRU cache. |
| `LLAMA_MOE_CRF_HALF_LIFE` | `64` | Calibrates expert retention decay rate for 256-expert architectures. |
| `GGML_VK_TOPK_MOE_WIDE` | `1` | Dedicated 512-lane wide top-K router shader. |
| `GGML_VK_TOPK_MOE_WAVE64` | `1` *(AMD RDNA only)* | Enables Wave64 SIMD execution for AMD RDNA2 (do NOT use on NVIDIA 32-thread warps). |
| `GGML_VK_PRERECORD` | `1` | Enables Vulkan command buffer prerecording. |

---

## Credits & License
- Architecture & original patches: Nicholas Tindle (`PS5LM`).
- Port, unified Linux patch, and multi-threaded POSIX pread adaptation: `PS5LM` team & contributors.
- Licensed under MIT / Apache-2.0 matching upstream `llama.cpp`.
