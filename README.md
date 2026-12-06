# pico-thor-qwen4

[中文文档](README.zh-CN.md)

A from-scratch, zero-PyTorch, pure CUDA C++ / PTX (`sm_110a`) inference engine and production HTTP server for **`Qwen4-35B-A3B-NVFP4` + `DFlash2`** on **NVIDIA DRIVE Thor** (Blackwell embedded SoC).

- **Zero disk weight conversion**: loads raw Hugging Face Safetensors directly in **`~21.9 s`** (with Layer-1 PLE n-gram embeddings streamed directly from NVMe via `O_DIRECT` + in-RAM cache at **0 VRAM**, overlapped with GPU Layer 0).
- **Near-ceiling Blackwell `sm_110a` utilization**: native 256-bit `ld/st.global.v8.u32` saturates Thor's LPDDR5X ceiling (**`263.2 GB/s`**), pushing `VERIFY_T8` to **`91.7%`** of hardware bandwidth, **`148–212 tok/s`** single-stream generation, and **`211–331 agg tok/s`** at 4-way concurrency (with **`202 agg tok/s`** under real production `temperature=1.0` sampling via 100% GPU Radix Top-K verification).
- **Full `4 × 262,144` concurrent context (`1,048,576` total positions)** + **in-slot GPU Prefix Cache** (`49.5×` TTFT speedup on multi-turn 20K+ conversations, `max_logit_diff = 0.00000` bit-exact; content-hash image-aware to prevent same-resolution collisions).
- **Native Multimodal Vision (`Qwen4` 27L ViT + 2×2 PatchMerger)**: pure CUDA/PTX `sm_110a` BF16 Vision Encoder (`851.77 MiB` VRAM, Blackwell `mma_bf16_m16n8k16` FlashAttention-2 with 0 spills, 3D interleaved `mRoPE` across QSA & 128-dim Indexer, `rope_delta` propagation through Decode/Verify/CUDA Graphs; toggleable via `--no-vision`).
- **Production OpenAI & Anthropic HTTP Server** (`server.py`): zero PyTorch / zero `transformers` (only `tiktoken`, `Pillow`, `numpy` + Python stdlib `asyncio`), `/v1/chat/completions` (incl. `image_url`), `/v1/messages` (incl. `image` in both `user` and `tool_result`), `/v1/messages/count_tokens`, `/v1/responses/input_tokens`, streaming multi-`tool_calls`, SSE keepalive heartbeats, instant client-disconnect cancellation, and seamless **Claude Code** compatibility (including pasted screenshots & `Read` tool images).

---

## Benchmarks on NVIDIA DRIVE Thor

### Hardware & Service Configuration

| Parameter | Value |
| --- | --- |
| **SoC / GPU** | NVIDIA DRIVE Thor — Blackwell `sm_110a`, 14 SMs @ 1.53 GHz, 24 MiB L2, 228 KiB SMEM/SM, 512 TMEM cols |
| **Memory** | `58.68 GiB` unified LPDDR5X / `42.50 GiB` GPU HugePages carveout (`vm.nr_hugepages=21760`, 0 swap) |
| **Measured DRAM Bandwidth** | `238.6 GB/s` (128-bit `uint4`) / **`263.2 GB/s`** (native 256-bit `ld/st.global.v8.u32`) |
| **Target Model** | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (`--dense-dtype fp8 --kv-dtype fp8`) |
| **Speculative Drafter** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (on-the-fly FP8, `0.000` AL loss) |
| **Optional Abliteration LoRA** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA) (exact FP32 rank-2 subspace projection, `416 KiB` VRAM, 0 overhead) |
| **Concurrency & Memory Footprint** | **`4 × 262,144`** KV + GPU Prefix Cache (`20.51 GiB` weights + `12.50 GiB` KV/state/cache = `33.01 GiB` GPU, **`7.97 GiB` GPU free**; engine RSS `689 MiB` + HTTP `134 MiB`, **`~13 GiB` host `MemAvailable`**) |

### 1. Standardized End-to-End HTTP Benchmarks (`scripts/thor_bench.py`)

| Benchmark | Prompt / Output | Default (`enable_thinking=true`, `t=0`) | No-Thinking (`enable_thinking=false`, `t=0`) | Production Stochastic (`temp=1.0`, `top_k=20`, `top_p=0.95`) | Correctness |
| --- | --- | ---: | ---: | ---: | --- |
| **`code_1x`** (C++17 LRU cache) | 56 / 320 tok | **`148.3 tok/s`** (TTFT `0.127 s`) | **`163.9 tok/s`** (TTFT `0.118 s`) | **`122.6 tok/s`** (nothink) | PASS |
| **`prose_1x`** (250-word technical essay) | 56 / 320 tok | **`74.0 tok/s`** (TTFT `0.112 s`) | — | — | PASS |
| **`struct_1x`** (12-record JSON array) | 61 / 320 tok | **`141.1 tok/s`** (TTFT `0.140 s`) | **`201.0–212.0 tok/s`** (`1.62–1.71 s`) | — | PASS |
| **`code_4x`** (4× concurrent Python, 256 tok) | 4×49 / 1,024 tok | **`211.1 agg tok/s`** (`4.85 s`, ~58/slot) | **`223.0 agg tok/s`** (`4.59 s`, ~60/slot) | **`202.4 agg tok/s`** (`5.06 s`, ~56/slot) | 4/4 PASS |
| **`code_4x` (long)** (4× concurrent Python, 512 tok) | 4×49 / 2,048 tok | — | **`263.6 agg tok/s`** (`7.77 s`, ~70/slot) | **`201.0 agg tok/s`** (`10.19 s`, thinking) | 4/4 PASS |
| **`prose_4x`** (4× concurrent essays, 256 tok) | 4×46 / 1,024 tok | **`191.3 agg tok/s`** (`5.35 s`, ~55/slot) | — | **`181.7 agg tok/s`** (`5.63 s`, ~50/slot) | 4/4 PASS |
| **`struct_4x`** (4× concurrent JSON, 256 tok) | 4×61 / 1,024 tok | — | **`331.0 agg tok/s`** (`3.09 s`, ~92/slot) | — | 4/4 PASS |
| **`prefill_24k`** (23.6K cold prefill + needle) | 23,583 / 37 tok | **`3,996.1 tok/s`** prefill · **`115–185 tok/s`** decode (TTFT `5.90 s`) | — | — | `ALPHA-9042-THOR` exact |
| **`prefill_96k`** (94.1K cold prefill + needle) | 94,147 / 41 tok | **`3,330.5–3,400.7 tok/s`** prefill · **`101.8–104.7 tok/s`** decode | — | — | `OMEGA-7731-BLACKWELL` exact |
| **`prefill_149k`** (149K cold prefill + needle*) | 149K / 45 tok | **`3,217.6 tok/s`** prefill · **`67.4 tok/s`** decode (TTFT `46.32 s`) | — | — | `THOR-4250-OK` exact |

*\*`prefill_149k` measured on the initial `pico-thor-qwen4` build prior to the `v8.u32` decode pass.*

### 2. Static CUDA Graph Kernel Profiler (`--profile`)

| Stage | Before Optimization | Current (`v8.u32` + P0/P1/P2 Split Graphs) | Speedup / Notes |
| --- | ---: | ---: | --- |
| **`DECODE_T1`** (`B=1`, no DFlash2) | `18.93 ms` (`52.8 tok/s`) | **`13.68 ms` (`73.1 tok/s`)** | **`+38.4%`** (Layer-0 overlapped PLE) |
| **`VERIFY_T8`** (`B=1`, 8-token verify) | `32.02 ms` | **`21.09 ms`** | **`+51.8%`** (`~92%` DRAM ceiling) |
| **`DFlash2_draft7`** (`B=1`, 5L + LM Head + Selector) | `6.96 ms` | **`3.46 ms`** | **`2.01×`** (`0.000` AL loss) |
| **`VERIFY_T8 + DFlash2_draft7`** (`B=1`) | `38.98 ms` | **`24.55 ms`** | **`+58.8%`** |
| **`BATCH4 DEC1`** (`B=4, blk=1, T=4`) | — | **`20.22 ms`** | **`198 agg tok/s`** floor even at `AL=1.0` |
| **`BATCH4 VER4 + DF4`** (`B=4, blk=4, T=16`) | `~115 ms` (old `blk=8` eager) | **`31.54 + 4.03 = 35.57 ms`** | **`M_TILES=2` sweet spot** (`COMMIT4 = 2.28 ms` hidden!) |
| **`BATCH4 VER8 + DF8`** (`B=4, blk=8, T=32`, greedy) | `~115 ms` (old eager) | **`56.67 + 7.72 = 64.39 ms`** | **`1.79×`** (`M_TILES=4` single-pass MoE/FP8/HC4) |
| **`BATCH4 VER8_STOCH`** (`B=4, blk=8`, `temp > 0`) | `+30–40 ms` CPU logits D2H | **`57.16 ms` (`+0.49 ms` GPU Radix Top-K)** | **`~80×` faster verification**, 0 host logits D2H |
| **`PREFILL_2048` / `PREFILL_24K`** | `403.5 / 430.7 ms` | **`400.33 / 430.97 ms`** | **`5,116 / 4,752 tok/s`** |

### 3. GPU Prefix Cache & Production Stability

| Verification / Production Metric | Measured Result |
| --- | --- |
| **`--test-kernels`** (46 `sm_110a` PTX / MMA / WY / QSA / NVFP4 / ViT FlashAttention-2 / GPU Radix Top-K / `v8` Commit self-tests) | **46/46 PASS**, 0 compiler warnings, 0 register spills |
| **`--test-vision`** (3 real-weight cases vs PyTorch Golden: `224×224`, `512×256`, 2-image batch) | **3/3 PASS** (`cos = 0.99942–0.99967`, `512×256` ViT in `27.9 ms`) |
| **`--test-parity`** (greedy DFlash2 ON vs OFF) & **`--test-batch4`** (`blk=8`) | **100% bit-exact** token parity (4/4 slots bit-exact vs solo) |
| **`--test-prefix-cache`** (6/6: Aligned Tip, Unaligned `pos%4==1`, Anchor retry, Cancel-Resume, Dense-exact) | **`max_logit_diff = 0.00000`**, `cos = 1.00000000` |
| **20.9K Multi-Turn Prefix Cache TTFT** | `5.44 s → 0.177 s` direct (**`30.7×`**) · `4,847 ms → 98 ms` via gateway (**`49.5×`**) |
| **47K Mid-Prefill Disconnect Cancel & Resume** | Aborted in `3.5 s`, preserved `18,432` cached Anchor tokens on retry |
| **Live Multi-Hour Claude Code Workload** (`112K–173K` context, 300+ turns) | **`96.8%–99.2%`** cache hit rate · `pf_p50 = 356–574 ms` · `/health 7.8–11.3 ms` · `0` OOM/nvmap errors |

---

## Architecture & Engineering Highlights

1. **Native Blackwell 256-bit `ld/st.global.v8.u32` Across Hot Kernels**:
   - Breaks Thor's 128-bit `uint4` ceiling (`238.6 GB/s`) up to **`263.2 GB/s`**: LM Head (`1.93 ms / 263.5 GB/s`), GDN `in_proj_qkv+z+a/b` (`1568 = 112×14` exact waves), QSA 4-way fused projections (`1232 = 88×14` exact waves), MoE Stage-1/Stage-2 (dual-loop `62` regs, 0 spills), and coherent GDN `S_state`.
2. **Exact-FP32 2-Row `v8.u32` GDN WY-8 (`src/kernels/gdn.cu`)**:
   - Streams FP32 `S_state` in a single pass (`48` regs, `3.8e-6` error), eliminating TF32 truncation drift that previously cost `-0.5` acceptance length while running `0.25 ms` faster than TF32. Prefill uses L2-resident Chunk-64 WY Tensor Core recurrence.
3. **5th-Gen `tcgen05` NVFP4 MoE & Deterministic Zero-Atomic Reduction (`src/kernels/moe_nvfp4.cu`)**:
   - Prefill uses native `sm_110a` `tcgen05` NVFP4 (`cuBLASLt`) with pre-quantized tokens and `128×4` swizzled UE4M3 scales. Decode/Verify (`T=1..63`) uses zero-atomic deterministic tree reduction `((0+1+2+3)+(4+5+6+7))`, guaranteeing 100% deterministic outputs across concurrency levels.
4. **Deterministic Long-Context Sparse QSA (`src/kernels/qsa.cu`)**:
   - Adaptive Union(64/32/16) `tcgen05` FP8 attention + full BF16 262K indexer with atomic-free `det_emit_256` and `bitonic_sort_u32_512` ascending union ordering — completely eliminating non-deterministic `L > 2048` logit drift (`max_logit_diff = 0.00000`).
5. **Exact DFlash2 Aux Tap & Strictly Causal Drafter (`src/kernels/dflash2.cu`)**:
   - Taps next-layer `attn_hc.mix(hyper)` at layers `{19, 23, 27, 31, 35}` with Split-14 Shared-KV FlashAttention, vectorized 2-tap grouped causal convolution, and single-block Rank-256 Top-16 `CandidateSelector`.
6. **Zero-Overhead Exact Orthogonal LoRA Projection (`src/kernels/hc4.cu`, `src/weights.cu`)**:
   - Exploits $W'x = (I - \alpha B_L B_L^T)(Wx)$ for uniform output-subspace abliteration LoRAs, fusing the FP32 rank-2 projection directly into HC4 residual injection (`416 KiB` VRAM, 0 NVFP4 requantization error, static CUDA Graph compatible).
7. **vLLM-Grade Continuous-Batching Daemon & HTTP Server (`src/main.cu`, `server.py`)**:
   - In-slot GPU Prefix Cache checkpoints (2 Tip + 4 Anchor per slot, `1.52 GiB` VRAM) with LRU slot routing and per-image `(span, grid, 64-bit blake2b hash)` tracking; per-step `poll/MSG_PEEK` client-disconnect cancellation; SRPT short-job-first prefill + decode interleaving; 4 s SSE keepalive heartbeats (`: keepalive` / `event: ping`); non-blocking `asyncio.to_thread` tokenization, image preprocessing, & JSON parsing.
8. **Pure CUDA/PTX Multimodal Vision Encoder & 3D Interleaved mRoPE (`src/kernels/vision.cu`, `src/kernels/qsa.cu`)**:
   - Loads all 333 BF16 `model.visual.*` tensors (`851.77 MiB`) directly from safetensors; executes `align_corners=True` bilinear `pos_embed`, 2D Axial RoPE (`head_dim=72`), zero-spill `mma_bf16_m16n8k16` FlashAttention-2 with `cu_seqlens` multi-image batching, and 2×2 `PatchMerger`. Text prefill applies interleaved `mRoPE` (`mrope_section=[11,11,10]`) to both QSA Q/K and 128-dim Indexer Q/K (preserving group-start 3D coordinates across compressed K boundaries) and propagates `rope_delta` through all static CUDA Graph decode/verify/commit steps.

---

## Repository Layout

```text
pico-thor-qwen4/
├── Makefile                   # nvcc -gencode arch=compute_110a,code=sm_110a build
├── src/
│   ├── common.cuh             # Qwen4-35B-A3B & DFlash2 constants, sm_110a PTX helpers
│   ├── safetensors.{hpp,cpp}  # Direct HF safetensors index + O_DIRECT PLE n-gram reader
│   ├── weights.{cuh,cu}       # Direct GPU loader + on-the-fly FP8 & NVFP4 scale swizzle + LoRA
│   ├── engine.{cuh,cu}        # Static CUDA Graphs, GPU prefix cache, continuous batching, tests
│   ├── main.cu                # CLI, --bench, --profile, self-tests & Unix IPC daemon
│   └── kernels/
│       ├── dense.{cuh,cu}     # 256-bit v8 FP8 GEMV, split-K inline MMA, tcgen05 cuBLASLt, Top-K
│       ├── hc4.{cuh,cu}       # Fused 4-stream Hyper-Connection + rank-2 subspace ablation
│       ├── ple.{cuh,cu}       # Layer-1 Per-Layer N-gram Embedding + dilated conv1d
│       ├── gdn.{cuh,cu}       # Gated DeltaNet: v8 T=1, FP32 WY-8 verify, Chunk-64 WY prefill
│       ├── qsa.{cuh,cu}       # Qwen Sparse Attention + deterministic BF16 262K indexer + 3D mRoPE
│       ├── vision.{cuh,cu}    # 27L BF16 ViT + sm_110a MMA FlashAttention-2 + 2x2 PatchMerger
│       ├── moe_nvfp4.{cuh,cu} # 256E top-8 NVFP4 MoE (v8 decode, zero-SMEM verify, tcgen05 prefill)
│       └── dflash2.{cuh,cu}   # 5-layer DFlash2 drafter + Split-14 attention + CandidateSelector
├── server.py                  # OpenAI & Anthropic async HTTP server (tiktoken + Pillow + numpy)
├── serve-qwen4.sh             # Dual-process supervisor (pico-qwen4 + server.py, wait -n)
├── ensure_hugepages.sh        # Pre-start HugePages (42.50 GiB) & journald RAM guard
├── install_service.sh         # Idempotent systemd installer for Thor
├── scripts/thor_bench.py      # Standardized streaming benchmark harness
├── scripts/export_vision_golden.py # Export PyTorch vision golden tensors for --test-vision
├── scripts/test_vision_e2e.py # End-to-end multimodal OpenAI & Anthropic verification suite
└── requirements.txt           # tiktoken>=0.7.0, Pillow>=10.0.0, numpy>=1.24.0
```

---

## Deployment Guide (NVIDIA DRIVE Thor)

### Step 1: Prerequisites

- **Hardware**: NVIDIA DRIVE Thor (`sm_110a`, 64 GiB unified memory recommended for `4 × 262K`)
- **Toolchain**: CUDA Toolkit 12.8+ / 13.x (`nvcc` supporting `sm_110a`), `g++` (C++20 + OpenMP)
- **Python**: Python 3.10+ with `tiktoken`, `Pillow`, and `numpy` (no PyTorch or `transformers` needed):

```bash
pip install -r requirements.txt
```

### Step 2: Download Raw Hugging Face Weights (Zero Conversion Needed)

```bash
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir models/Qwen4-35B-A3B-NVFP4

# Optional (strongly recommended): DFlash2 speculative drafter (~2x decode speedup)
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/Qwen4-35B-A3B-Dflash2

# Optional: Rank-2 orthogonal abliteration LoRA (416 KiB VRAM, toggled via PICO_LORA_DIR)
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### Step 3: Build & Verify

```bash
make -j$(nproc)

# 1) Run 46 sm_110a PTX / kernel unit tests (no weights required for core tests)
./build/pico-qwen4 --test-kernels

# 1b) Optional: verify Vision Encoder against PyTorch Golden tensors
# python3 scripts/export_vision_golden.py --model models/Qwen4-35B-A3B-NVFP4 --out /tmp/vision_golden.bin
./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --test-vision /tmp/vision_golden.bin

# 2) Verify 100% bit-exact greedy parity (DFlash2 ON vs OFF)
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-parity --max-tokens 128

# 3) Verify 6/6 bit-exact GPU prefix cache (max_logit_diff = 0.00000)
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-prefix-cache

# 4) Run per-component CUDA Graph profiler
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --profile
```

### Step 4: Configure Thor Memory Carveout (Important on DRIVE OS)

On DRIVE OS RT kernels, `nvmap_page_pool` does not shrink back to the host once allocated. Reserving `21760 × 2 MiB` (`42.50 GiB`) of HugePages keeps the full `4 × 262,144` KV/prefix-cache pool comfortably inside GPU memory (`~7.97 GiB` GPU headroom) while leaving `~13 GiB` of true host `MemAvailable`:

```bash
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
```

### Step 5: Run Interactively or Install as a `systemd` Service

**Interactive foreground launch:**

```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_DENSE_DTYPE=fp8 \
PICO_KV_DTYPE=fp8 \
PICO_MAX_SLOTS=4 \
PICO_MAX_CONTEXT=262144 \
PICO_PORT=8000 \
./serve-qwen4.sh
```

*(Add `PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA"` to enable the optional LoRA adapter. Vision is enabled by default using `851.77 MiB` VRAM; pass `PICO_EXTRA_ARGS="--no-vision"` to disable it for text-only deployments, or tune `PICO_MAX_PIXELS` — default `4194304` — to adjust max image resolution. If your CUDA / Python toolchain lives in a non-standard directory, pass `PICO_EXTRA_PATH`, `PICO_EXTRA_LD_LIBRARY_PATH`, and `PICO_PYTHON`.)*

**Production `systemd` service (`qwen4.service` with auto-restart + HugePages guard + 64 MiB journald cap):**

```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 \
PICO_MAX_CONTEXT=262144 \
./install_service.sh

# Check status & logs
systemctl status qwen4.service
journalctl -u qwen4.service -f
```

### Step 6: API Usage & Reproducing Benchmarks

**Health check:**
```bash
curl http://127.0.0.1:8000/health
# {"status": "ok", "model": "qwen4-35b-a3b"}
```

**OpenAI Chat Completions (with optional `enable_thinking: false`):**
```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a C++17 LRU cache."}],
    "max_tokens": 512,
    "stream": true
  }'
```

**Anthropic Messages API (Claude Code compatible):**
```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="local-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude
```

**Reproduce the full HTTP benchmark suite:**
```bash
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --out bench_results.json
# Without thinking mode:
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
```

---

## Multi-Stream Scaling Architecture (100% Lossless)

Because Qwen4-35B-A3B is heavily sparse (`2.35 GB` dense weights vs `18.12 GB` across 256 routed NVFP4 experts) and single-stream DFlash2 (`blk=8`) already amortizes dense weights `8×`, moving naively from `B=1` (`M=8`) to `B=4` (`M=32`) expands unique active MoE experts from `~40` to `~130–155` per layer (`9–11 GB` per step on `263.2 GB/s` LPDDR5X). All four lossless concurrency optimizations are now implemented and verified:

- [x] **GPU-side exact Radix Top-K (`1 <= K <= 256`) & speculative rejection verification** (`dense.cu`): single DRAM pass + FP64 softmax/top-p + mixed greedy/stochastic batch support with **`+0.49 ms`** overhead and **0 bytes** of host logits transfer (`code_4x` at `temp=1.0`: `~125 → 202.4 agg tok/s`)
- [x] **Batch-adaptive causal DFlash2 block length** (`engine.cu`): `blk=8` for `B=1..2`; at `B=3..4`, defaults to the `M_TILES=2` sweet spot (`blk=4`, `35.57 ms/step` vs `64.39 ms` at `blk=8`), auto-downgrades to `blk=1` (`20.22 ms`) when `mean_ema_al < 1.65` with periodic `blk=4` probes, and auto-upgrades to `blk=8` on near-copy workloads (`>= 6.5`) — overrideable via `PICO_BATCH_BLK={1,4,6,8,auto}`
- [x] **Unified Split Static CUDA Graphs for `B=1..4` across ANY slot permutation** (`BatchStepMeta`): Embed + Layer-0 graph runs on GPU concurrently with deduplicated LBA-sorted CPU `lookup_bf16_batch` PLE I/O, followed by Layers 1..39 + 3D-grid GDN/QSA/DFlash2/parallel-CTA Selector + static-graph 256-bit `v8.u32` GDN commit (`COMMIT4 = 2.28 ms` fully overlapped behind DFlash2)
- [x] **Zero-spill `M_TILES=2/4` FP8 MMA, 8-wave HC4, single-pass `M_TILES=2/4` NVFP4 MoE**, plus `/v1/messages/count_tokens` & `/v1/responses/input_tokens` routes in `server.py`

---

## License

[MIT](LICENSE)
