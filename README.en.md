![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="DEPLOY_AGENT.md">Agent Auto-Deploy Playbook</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.2.1">Release v0.2.1</a>
</p>

# pico-thor-qwen4

A from-scratch, zero-PyTorch, zero-`transformers`, pure CUDA C++ / PTX (`sm_110a`) inference engine and production HTTP server for **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` + Native Lossless BF16 27L Vision Encoder** on **NVIDIA DRIVE Thor** (Blackwell embedded SoC) — loading raw Hugging Face Safetensors directly with **100% bit-exact BF16 sparse indexing**, strict zero-precision-loss NVFP4 execution, and up to **`8 × 262K`** static concurrent slots.

---

## One-Sentence Auto-Deploy (Paste to Your Coding Agent)

Paste this single sentence into **Claude Code / Codex / OpenClaw / Cursor** on your Thor machine — your agent will fetch [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md) and automatically run environment checks, HugePages setup, weight download, lossless verification, and `systemd` deployment:

```text
Read and strictly follow https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md to deploy and verify pico-thor-qwen4 on this NVIDIA DRIVE Thor machine (default 4×262K; use 8×262K if I specify 8 slots).
```

---

## Benchmarks on NVIDIA DRIVE Thor (`8×262K` · 100% Lossless Defaults)

![pico-thor-qwen4 benchmark overview](assets/benchmarks-en.png)

### 1. Single-Stream & 4-Way Concurrent Decode (All Sampling Modes, Default FP8 DFlash2 + LoRA + Vision)

| Workload | Output | No-Thinking (`t=0`) | Thinking ON (`t=0`) | Production Stochastic (`temp=1.0, top_k=20, top_p=0.95`) | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| **Solo Code (`code_1x`)** | 320 tok | **`161.4 tok/s`** | **`149.1 tok/s`** | **`162.4 tok/s`** | PASS |
| **Solo Prose (`prose_1x`)** | 320 tok | **`76.5 tok/s`** | **`78.3 tok/s`** | **`78.2 tok/s`** | PASS |
| **Solo JSON (`struct_1x`)** | 320 tok | **`216.6 tok/s`** | **`162.0 tok/s`** | **`181.2 tok/s`** | PASS |
| **4-Way Code (`code_4x`)** | 4×512 / 4×256 | **`250.3 dec`** (`231.1 wall`) | **`222.1 dec`** (`203.2 wall`) | **`236.1 dec`** (`207.9 wall`) | 4/4 PASS |
| **4-Way Prose (`prose_4x`)** | 4×320 tok | **`181.8 dec`** (`171.4 wall`, `46.0`/slot) | — | — | 4/4 PASS |
| **4-Way JSON (`struct_4x`)** | 4×256 tok | **`375.3 dec`** (`338.3 wall`) | **`245.9 dec`** (`217.0 wall`) | **`335.2 dec`** (`296.2 wall`) | 4/4 PASS |

### 2. High-Concurrency Code & Realistic Pi Coding Agent (Isolated `8×262K`)

**(a) Pure Code Concurrency (`512` output tokens/slot, `temp=0.0`)**

| Concurrency | Mode | Aggregate Decode (`tok/s`) | End-to-End Wall (`tok/s`) | Per-Slot Median (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2-way** | No-Thinking | **`167.3`** | `159.7` | **`83.7`** | `0.19 s` |
| **4-way** | No-Thinking | **`245.3`** | `221.3` | **`61.2`** | `0.30 s` |
| **6-way** | No-Thinking | **`236.3`** | `214.0` | **`39.0`** | `0.41 s` |
| **8-way** | No-Thinking | **`269.1`** | `249.5` | **`33.1`** | `0.52 s` |
| **4 / 6 / 8-way** | Thinking ON | **`219.1 / 234.5 / 243.5`** | `198.3 / 213.6 / 229.9` | **`53.9 / 37.9 / 30.1`** | `0.27–0.48 s` |
| **8-way JSON** | No-Thinking (`256 tok`) | **`433.6`** | `383.5` | **`53.7`** | `0.45 s` |

**(b) Realistic Multi-Turn Pi Coding Agent (`~16K` repo context + 6 tool schemas per agent)**

Turn 1 validates 100% tool calling (`4/4`, `6/6`, `8/8`); Turn 2 hits **`99.1%–99.4%`** GPU prefix cache and streams `512` tokens of complete C++20 patches & unit tests:

| Concurrent Agents | Sampling Mode | Prefix Cache Hit | TTFT p50 | Aggregate Decode (`tok/s`) | Per-Agent Median (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agents** | Greedy / No-Thinking | `99.1%` | **`0.43 s`** | **`224.0`** | **`55.9`** |
| **6 Agents** | Greedy / No-Thinking | `99.4%` | **`0.42 s`** | **`239.5`** | **`37.2`** |
| **8 Agents** | Greedy / No-Thinking | `99.4%` | **`0.50 s`** | **`271.5`** | **`32.5`** |
| **8 Agents (Prod)** | `temp=0.6` / Thinking ON | `99.4%` | **`0.51 s`** | **`233.9`** | **`29.0`** |

### 3. Full-Range Cold Prefill (`24K → 256K`) & `2 × 146K` Concurrent Decode

**(a) Single-Stream Cold Prefill + Long-Context Decode (100% Exact BF16 Indexer, `cached=0`)**

| Context Tier | Prompt Tokens | Cold Prefill (`tok/s`) | Cold TTFT | No-Thinking Decode | Thinking Decode | Needle Check |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`24K`** | `23,470 tok` | **`6,715.1 tok/s`** | **`3.50 s`** | **`65.0 tok/s`** | **`76.9 tok/s`** | `ZEK-578112` exact |
| **`34K`** | `33,854 tok` | **`6,723.1 tok/s`** | **`5.04 s`** | **`71.2 tok/s`** | **`70.2 tok/s`** | `ZEK-806344` exact |
| **`136K`** | `139,089 tok` | **`6,137.3 tok/s`** | **`22.66 s`** | **`62.3 tok/s`** | **`103.3 tok/s`** | `ZEK-874723` exact |
| **`205K`** | `209,169 tok` | **`5,888.4 tok/s`** | **`35.52 s`** | **`62.1 tok/s`** | **`95.2 tok/s`** | `ZEK-423156` exact |
| **`256K`** | `260,709 tok` | **`5,740.4 tok/s`** | **`45.42 s`** | **`57.7 tok/s`** | **`89.6 tok/s`** | `ZEK-136851` exact |

*Note: Table above is end-to-end live HTTP (incl. tokenization, IPC, and first-token decode; with Thinking ON: `24K` `6,670.1 tok/s / 3.52 s`, `256K` `5,712.2 tok/s / 45.64 s`, 7/7 needle exact). Wave 2 delivers **`+12.3%–12.8%`** additional cold-prefill speedup over Wave 1 (`256K` TTFT `53.45 s → 50.54 s → 45.42 s`). At 260K context, peak solo decode with DFlash2 reaches **`105.7 tok/s`** (pure target `--no-dflash`: **`60.6 tok/s`**).*

**(b) True 100% Overlapped `2 × 146K` (>128K) Concurrent Decode**

Both slots load distinct ~146K repository contexts first (cold prefill **`5,134 tok/s`**, `28.5 s`/slot), then launch `512`-token generation simultaneously:

| Workload | Slot 0 (`146.2K` ctx) | Slot 1 (`146.8K` ctx) | Aggregate Decode | Behavior |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K Pure Code** (No-Thinking) | **`79.2 tok/s`** (TTFT `0.19 s`) | **`97.7 tok/s`** (TTFT `0.41 s`) | **`176.9 tok/s`** (`~88.5`/slot) | **~Zero drop** vs short-context 2-way (`82.2`/slot) |
| **2 × 146K Prose / Analysis** (No-Thinking) | **`53.3 tok/s`** | **`48.1 tok/s`** | **`101.4 tok/s`** (`~50.7`/slot) | QSA Top-512 sparse + $O(1)$ GDN state |

### 4. Hardware Memory-Bandwidth Roofline (Pure Decode Without Speculative Decoding · Zero Precision Loss)

Without speculative decoding (`--no-dflash`), decoding is bounded by Thor's 256-bit LPDDR5X-8533 memory bus (`273.1 GB/s` raw pin limit; **`265.7–268.4 GB/s`** measured streaming read peak; `0.35 ms` floor for `591` empty CUDA Graph node transitions). With **0-ULP deferred GDN `M=4` state writeback, single-wave HC4 (`48/66 regs`), MoE S1 Tensor Core MMA + 336-CTA dynamic queue, 5→2 fused PLE, and 28-CTA parallel argmax**, pure decode now reaches the physical silicon wall across all batch sizes:

| Concurrency (`pos=2K`, 26L LoRA) | Bytes / Step (`gdn_M=4`) | Physical Transfer Floor | Measured (CUDA Graph) | Gain vs v0.2.1 | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`B=1` Solo** | **`~3.01 GB`** (GDN `1.09` + MoE `0.73` + LM `0.51` + HC4 `0.35` + QSA `0.31`) | `11.68 ms` (incl. `0.35ms` graph floor) | **`12.86 ms` (`77.8 tok/s`)** | **`+4.0%–5.1%`** | Phase 0 `12.67 ms (78.9 tok/s)`, **`~89.5%`** peak DRAM BW |
| **`B=4` Concurrent** | **`~4.83 GB`** (~30 experts + dense/LM + 4×GDN `M=4`) | `~18.2 ms` | **`18.12 ms` (`220.8 agg`, `55.2`/slot)** | **`+7.2%–9.5%`** | **At hardware bandwidth ceiling** |
| **`B=8` Concurrent** | **`~6.91 GB`** (~55 experts + dense/LM + 8×GDN `M=4`) | `~23.0 ms` | **`23.25 ms` (`344.1 agg`, `43.0`/slot)** | **`+11.7%`** | **At hardware bandwidth ceiling**; higher solo speed via DFlash2 |

### 5. Native Qwen4-VL Multimodal Vision (100% Lossless BF16 27L ViT)

Enabled by default directly from raw Safetensors (**27-layer BF16 ViT + 2×2 Spatial Merger**, **`851.8 MiB`** VRAM; pass `--no-vision` to disable), featuring 3D interleaved M-RoPE, OpenAI `image_url` (base64/data URI) and Anthropic `image` blocks, and **Q-tiled cuBLAS BF16 Tensor Core** vision attention (**`6.6×–7.1×`** faster on large images):

| Image (`8×262K` + DFlash2 + LoRA, No-Thinking `t=0`) | Total Prompt Tokens | End-to-End TTFT (incl. ViT) | Decode Speed | Quality Check |
| --- | ---: | ---: | ---: | --- |
| **`assets/banner.png`** (high-res banner) | `1,879 tok` | **`2.83 s`** | **`107.2 tok/s`** | Accurate OCR & layout |
| **`assets/benchmarks.png`** (high-res chart grid) | `3,719 tok` | **`12.69 s`** | **`127.3 tok/s`** | Accurate chart extraction |

### 6. Standard Quality Evals & Zero-Compromise Verification

| Evaluation / Check | Measured Result |
| --- | --- |
| **OpenAI HumanEval (164/164 unit tests)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`154 / 164 = 93.90% Pass@1`**, avg **`210.7 tok/s`** |
| **GSM8K (100 problems)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`98 / 100 = 98.0% Exact Match`**, avg **`164.7 tok/s`** |
| **QSA Sparse Indexer Top-512 Recall** (unconditional BF16, zero lossy approximations) | **`100.00%` (512/512)**; `tcgen05` Flash-Sparse-4 V4 accumulates in FP32 TMEM (`max_err = 0.00073`) |
| **`--test-kernels`** (63 `sm_110a` PTX / `tcgen05` / MMA / WY / QSA / NVFP4 / 5 ViT self-tests) | **63/63 PASS**, 0 compiler warnings, 0 register spills |
| **`--test-parity`** (greedy DFlash2 ON vs OFF) & **`--test-batch4`** (`blk=8`) | **100% bit-exact** (4/4 concurrent slots bit-exact vs solo, `130.3 agg`; GDN `M=4` vs `M=1` 0-ULP bit-exact across 4×128 tok) |
| **`--test-prefix-cache`** (7/7 incl. cross-slot D2D clone & 3-tier eviction) | **7/7 PASS**, `max_logit_diff = 0.000000`, `cos = 1.00000000` |
| **20.9K Multi-Turn Prefix Cache TTFT** | `5.44 s → 0.177 s` direct (**`30.7×`**) · `4,847 ms → 98 ms` via gateway (**`49.5×`**) |
| **Live Multi-Hour Claude Code Workload** (`112K–173K` context, 300+ turns) | **`96.8%–99.2%`** cache hit · `pf_p50 = 356–574 ms` · `/health 8 ms` · `0` nvmap/OOM errors |

---

## Thor HugePages Sizing Guide (Required on DRIVE OS)

On DRIVE OS RT kernels (`58.68 GiB` usable unified RAM, `2 MiB` HugePages), `nvmap_page_pool` does not shrink back to host RAM. **Always reserve `vm.nr_hugepages` before running long contexts**:

| Tier | Concurrency × Context | Recommended `vm.nr_hugepages` | GPU Carveout (`2 MiB/page`) | Engine GPU Usage (Weights+FP8 DFlash2+KV) | GPU Free | Recommended `PICO_PLE_CACHE_MB` | Host `MemAvailable` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Lightweight** | `1 × 262,144` | **`16384`** | `32.00 GiB` | `~23.6 GiB` | `~8.4 GiB` | `2048` (default) | `~23 GiB` |
| **Recommended Default** | **`4 × 262,144`** (`1.05M` pos) | **`21760`** | **`42.50 GiB`** | **`~32.85 GiB`** (`2 Tip + 4 Anchor`) | **`~7.8 GiB`** | `2048` (default) | **`~13.0 GiB`** |
| **Max Concurrency** | **`8 × 262,144`** (`2.10M` pos) | **`24576`** | **`48.00 GiB`** | **`~46.11 GiB`** (incl. 852 MiB ViT, `1 Tip + 1 Anchor`) | **`1.89 GiB`** (`2.81 GiB` `--no-vision`) | **`1024`** (recommended) | **`~5.7 GiB`** |

```bash
# Reserve HugePages (21760 for 4x262K; 24576 for 8x262K)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
cat /proc/sys/vm/nr_hugepages && free -h
```

---

## Manual Deployment Guide (NVIDIA DRIVE Thor)

> Full autonomous instructions also live in [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md).

### 1. Prerequisites & Raw Weight Download (Zero Conversion)

```bash
pip install -r requirements.txt  # tiktoken (+ Pillow/numpy for multimodal images; zero PyTorch/transformers)

mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# Optional: Rank-2 orthogonal abliteration LoRA (416 KiB VRAM)
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### 2. Build, Verify & Launch Production `systemd` Service

```bash
make -j$(nproc)

# 63 kernel tests (incl. 5 ViT vision tests) + 100% bit-exact greedy parity
./build/pico-qwen4 --test-kernels
./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 --test-parity --max-tokens 128

# Reserve HugePages and install production systemd service (default 4x262K)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh
```

*(For `8×262K`, pass `PICO_MAX_SLOTS=8 PICO_HUGEPAGES=24576 PICO_PLE_CACHE_MB=1024`; for non-standard CUDA/Python paths, pass `PICO_EXTRA_PATH`, `PICO_EXTRA_LD_LIBRARY_PATH`, and `PICO_PYTHON`.)*

### 3. API Usage (OpenAI & Claude Code Native)

```bash
curl http://127.0.0.1:8000/health

# OpenAI /v1/chat/completions (/v1/responses and /v1/responses/input_tokens also supported)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a C++17 LRU cache."}],"max_tokens":512,"stream":true}'

# Native Claude Code (Anthropic /v1/messages + /v1/messages/count_tokens)
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="local-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude

# Reproduce standardized HTTP benchmark
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
```

---

## Architecture & Engineering Design

- **Hardware & Defaults**: NVIDIA DRIVE Thor (Blackwell `sm_110a`, 14 SMs @ 1.53 GHz, 24 MiB L2, 228 KiB SMEM/SM, 512 TMEM cols, **`265.7–268.4 GB/s`** measured streaming LPDDR5X read peak), `--dense-dtype fp8 --kv-dtype fp8`, default **FP8 DFlash2 + shared FP8 `lm_head`** + **Lossless BF16 27L ViT** (`--no-vision` to disable).
- **Native Multimodal Vision Encoder (`src/kernels/vision.{cuh,cu}`, `server.py`)**: 27-layer BF16 ViT + 2×2 Spatial Merger + 3D interleaved M-RoPE + Q-tiled cuBLAS BF16 Tensor Core vision attention (`6.6×–7.1×` faster on large images), supporting `VREQ` binary IPC and OpenAI/Anthropic image APIs.
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4 (`src/kernels/qsa.cu`)**: Full FP32 TMEM accumulation, direct zero-hash/zero-sort union builder, unconditional 100% bit-exact BF16 262K sparse indexing; Prefill >32K automatically switches to a 2-CTA/SM 7-warp warp-specialized `tcgen05` BF16 indexer (`N=128` double-buffered + single-pass `idx_k_comp` scan eliminating intermediate score writeback), plus 256-bit `v8` MMA scorer and warp-uniform radix Top-512 selector for 260K decode.
- **Native Grouped `tcgen05` NVFP4 MoE, Batched/Single-Wave HC4 & Fused Decode (`src/kernels/moe_nvfp4.cu`, `hc4.cu`, `ple.cu`, `dense.cu`)**: Hybrid prefill combining native `sm_110a` grouped `tcgen05.mma.kind::mxf4nvf4.block_scale.block16` (fused 8×ILP SwiGLU + hardware NVFP4 quant for small experts `c<=48`, overlapped with shared expert) + 4-stream `cublasLt` for large experts, plus 4-stream batched HC4 prefill; `T=1..64` 1-CTA fused routing, paired `ue4m3x4` decode, `S1` Tensor Core MMA, `336-CTA` dynamic expert queue, single-wave HC4 (`48/66 regs`), 5→2 fused PLE, and 28-CTA parallel argmax.
- **2-Way PLE Userspace Cache + True Overlapped Layer-0 Prefetch (`src/safetensors.cpp`, `src/engine.cu`)**: Streams Layer-1 PLE n-gram rows via `O_DIRECT` + 4 KiB page coalescing at **0 VRAM**, overlapping NVMe I/O with Layer 0.
- **Exact-FP32 GDN (0-ULP `M=4` Deferred Writeback & 2-CTA/SM `tcgen05` Chunk-64) & Production Continuous-Batching Daemon (`src/kernels/gdn.cu`, `src/main.cu`, `server.py`)**: FP32 2-Row `v8.u32` GDN WY-8 + 0-ULP `M=4` deferred state writeback + 2-CTA/SM zero-transpose `tcgen05` inter-chunk & bank-conflict-free Chunk-64 solve prefill; unified `B=1..8` split static CUDA Graphs, batch-adaptive DFlash2 block length, GPU exact Radix Top-K & penalty sampling, cross-slot D2D prefix clone + 3-tier eviction protection, `BREQ`/`VREQ` binary IPC, 4 s SSE keepalives, and instant disconnect cancellation.

---

## Ongoing Optimization & Roadmap (TODO)

- [ ] **Evaluate [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)** (native MTP first-token anchor + parallel DFlash2 block): verified native `mtp.*` weights exist in on-board `Qwen4-35B-A3B-NVFP4`; evaluate AL and throughput gains on Thor.
- [ ] **Evaluate DFlash2 + Compact DDTree verification** (Issue `#3`): explore Thor-friendly compact draft trees (`N=8–12`) compatible with stateful 30L GDN recurrence and MoE DRAM limits.
- [ ] **Evaluate [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)** (latent-space recurrent-depth loop adapter): investigate reasoning quality vs latency trade-offs on Thor.
- [ ] **Multi-hour `8 × 262K` soak testing & multi-slot scheduling tuning**.

---

## Acknowledgements

- Special thanks to **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)** — this project was directly inspired by and built referencing `pico-dgx-ds4`'s pure-CUDA, zero-framework philosophy and engineering design, adapted and deeply optimized for NVIDIA DRIVE Thor (`sm_110a`) and Qwen4-35B-A3B.
- Thanks to [`RadixArk`](https://huggingface.co/RadixArk) for releasing `Qwen4-35B-A3B-NVFP4` and `Qwen4-35B-A3B-Dflash2`, and to [`OpenUncensored`](https://huggingface.co/OpenUncensored) for the optional orthogonal abliteration LoRA.

---

## License

[MIT](LICENSE)
