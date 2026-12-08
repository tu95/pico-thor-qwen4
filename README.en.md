![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="DEPLOY_AGENT.md">Agent Auto-Deploy Playbook</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.3.0">Release v0.3.0</a>
</p>

# pico-thor-qwen4

A from-scratch, zero-PyTorch, zero-`transformers`, pure CUDA C++ / PTX (`sm_110a`) inference engine and production HTTP server for **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` + Native Lossless BF16 27L Vision Encoder** on **NVIDIA DRIVE Thor** (Blackwell embedded SoC) — loading raw Hugging Face Safetensors directly with **100% bit-exact BF16 sparse indexing**, strict zero-precision-loss NVFP4 execution, up to **`8 × 262K`** static concurrent slots, and **`4 × 262K`** as the recommended production sweet spot.

**What's New in `v0.3.0`**:
- **`cuBLAS 13.11` Hybrid Grouped NVFP4 MoE (Mode 9) + Boot-Time FP8 Heuristic Autotuner**: Strictly zero precision loss (`63/63 --test-kernels` PASS, `moe_tcgen05_nvfp4 rel_l2=0, max_err=0`), pushing live cold prefill to **`6,883 / 6,834 / 6,223 tok/s`** at `24K / 34K / 136K` (pure engine `--profile` up to **`7,453 tok/s`**), 4-way Code to **`281.8 agg` (`68.5 tok/s` per-slot median)**, and 4-agent Pi Coding to **`282.3 agg` (`70.6 tok/s` per-agent)**; automatically falls back to Mode 5 on CUDA 13.2.
- **Self-Contained Offline CUDA 13 + `cuBLAS 13.11` Runtime (GitHub Release `v0.3.0`)**: Even on a **brand-new stock CUDA 12.x DRIVE OS Thor car unit** (no CUDA 13, no `nvcc`, not even `g++`), run `./scripts/setup_cuda13_thor.sh` to install user-mode CUDA 13.2 forward-compat + `cuBLAS 13.11.0.59` + the verified prebuilt `sm_110a` binary — zero OS/driver changes, zero `LD_LIBRARY_PATH` setup (add `--with-toolkit` for an optional `73 MiB` offline `nvcc 13.2` compiler to rebuild from source).

---

## One-Sentence Auto-Deploy (Paste to Your Coding Agent)

Paste this single sentence into **Claude Code / Codex / OpenClaw / Cursor** on any NVIDIA DRIVE Thor machine (including a fresh stock CUDA 12.x car unit) — your agent will fetch [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md), pull the self-contained CUDA 13 + `cuBLAS 13.11` runtime from Release `v0.3.0`, and automatically complete HugePages setup, weight download, lossless verification, and `systemd` deployment:

```text
Read and strictly follow https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md to deploy and verify pico-thor-qwen4 on this NVIDIA DRIVE Thor machine: pull the self-contained CUDA 13 + cuBLAS 13.11 runtime and prebuilt binary from GitHub Release v0.3.0 (no OS/driver changes needed), defaulting to the 4×262K sweet-spot tier (or 8×262K only if I explicitly ask for 8 slots).
```

---

## Benchmarks on NVIDIA DRIVE Thor (`v0.3.0` · `cuBLAS 13.11` + Mode 9 + FP8 Autotune · 100% Lossless Defaults)

![pico-thor-qwen4 benchmark overview](assets/benchmarks-en.png)

> **Why `4×262K` is the Recommended Production Sweet Spot**: All tables below are measured on the fully loaded **`8×262K` + FP8 DFlash2 + 26L LoRA + 27L BF16 Vision** deployment. At **4-way concurrency**, aggregate throughput already reaches `281.8–282.3 tok/s` while keeping per-user speed crisp at **`68.5–70.6 tok/s`** with `~7.8 GiB` GPU and `~13.0 GiB` host RAM headroom. Scaling further to 8-way only nudges aggregate throughput slightly while halving per-slot experience to `36–40 tok/s`.

### 1. Single-Stream & 4-Way Concurrent Decode (All Sampling Modes, Default FP8 DFlash2 + LoRA + Vision)

| Workload | Output | No-Thinking (`t=0`) | Thinking ON (`t=0`) | Production Stochastic (`temp=1.0, top_k=20, top_p=0.95`) | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| **Solo Code (`code_1x`)** | 320 tok | **`153.7 tok/s`** | **`119.7 tok/s`** | **`191.5 tok/s`** | PASS |
| **Solo Prose (`prose_1x`)** | 320 tok | **`72.6 tok/s`** | **`85.8 tok/s`** | **`66.4 tok/s`** | PASS |
| **Solo JSON (`struct_1x`)** | 320 tok | **`204.8 tok/s`** | **`162.8 tok/s`** | **`195.6 tok/s`** | PASS |
| **4-Way Code (`code_4x`)** | 4×512 / 4×256 | **`227.6 dec`** (`217.9 wall`) | **`215.5 dec`** (`192.0 wall`) | **`209.5 dec`** (`194.8 wall`) | 4/4 PASS |
| **4-Way Prose (`prose_4x`)** | 4×320 tok | **`177.9 dec`** (`167.7 wall`, `44.8`/slot) | — | — | 4/4 PASS |
| **4-Way JSON (`struct_4x`)** | 4×256 tok | **`345.4 dec`** (`318.6 wall`) | **`265.0 dec`** (`231.2 wall`) | **`330.1 dec`** (`299.7 wall`) | 4/4 PASS |

### 2. High-Concurrency Code & Realistic Pi Coding Agent (Isolated `8×262K`)

**(a) Pure Code Concurrency (`512` output tokens/slot, `temp=0.0`)**

| Concurrency | Mode | Aggregate Decode (`tok/s`) | End-to-End Wall (`tok/s`) | Per-Slot Median (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2-way** | No-Thinking | **`208.5`** | `191.9` | **`104.3`** | `0.17 s` |
| **4-way (Sweet Spot)** | No-Thinking | **`281.8`** | `259.4` | **`68.5`** | `0.26 s` |
| **6-way** | No-Thinking | **`274.9`** | `250.5` | **`45.4`** | `0.38 s` |
| **8-way** | No-Thinking | **`287.5`** | `257.6` | **`36.2`** | `0.50 s` |
| **4 / 6 / 8-way** | Thinking ON | **`217.1 / 211.8 / 243.1`** | `199.3 / 202.7 / 232.9` | **`54.4 / 35.3 / 30.3`** | `0.26–0.46 s` |
| **8-way JSON** | No-Thinking (`256 tok`) | **`452.6`** | `407.2` | **`56.5`** | `0.37 s` |

**(b) Realistic Multi-Turn Pi Coding Agent (`~26K` repo context + 6 tool schemas per agent)**

Turn 1 validates 100% tool calling (`4/4`, `6/6`, `8/8`); Turn 2 hits **`99.76%–99.77%`** GPU prefix cache and streams `512` tokens of complete C++20 patches & unit tests:

| Concurrent Agents | Sampling Mode | Prefix Cache Hit | TTFT p50 | Aggregate Decode (`tok/s`) | Per-Agent Median (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agents (Sweet Spot)** | Greedy / No-Thinking | `99.76%` | **`0.31 s`** | **`282.3`** | **`70.6`** |
| **6 Agents** | Greedy / No-Thinking | `99.76%` | **`0.41 s`** | **`278.2`** | **`47.4`** |
| **8 Agents** | Greedy / No-Thinking | `99.76%` | **`0.51 s`** | **`321.7`** | **`39.6`** |
| **8 Agents (Prod)** | `temp=0.6` / Thinking ON | `99.77%` | **`0.50 s`** | **`229.5`** | **`27.7`** |

### 3. Full-Range Cold Prefill (`24K → 256K`) & `2 × 146K` Concurrent Decode

**(a) Single-Stream Cold Prefill + Long-Context Decode (100% Exact BF16 Indexer, `cached=0`)**

| Context Tier | Prompt Tokens | Cold Prefill (`tok/s`) | Cold TTFT | No-Thinking Decode | Thinking Decode | Needle Check (Off/On) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`24K`** | `23,526 tok` | **`6,883.0 tok/s`** | **`3.42 s`** | **`85.6 tok/s`** | **`120.4 tok/s`** | 2/2 exact |
| **`34K`** | `34,037 tok` | **`6,833.8 tok/s`** | **`4.98 s`** | **`87.1 tok/s`** | **`95.5 tok/s`** | 2/2 exact |
| **`136K`** | `138,864 tok` | **`6,222.9 tok/s`** | **`22.31 s`** | **`85.8 tok/s`** | **`99.8 tok/s`** | 2/2 exact |
| **`205K`** | `208,799 tok` | **`5,902.6 tok/s`** | **`35.37 s`** | **`82.3 tok/s`** | **`79.9 tok/s`** | 2/2 exact |
| **`256K`** | `260,192 tok` | **`5,710.7 tok/s`** | **`45.56 s`** | **`84.1 tok/s`** | **`82.1 tok/s`** | 2/2 exact |

*Note: Table above is end-to-end live HTTP (incl. tokenization, IPC, and first-token decode; with Thinking ON: `24K` `6,806.2 tok/s / 3.45 s`, `34K` `6,708.5 / 5.07 s`, `136K` `6,167.9 / 22.51 s`, `256K` `5,710.6 / 45.56 s`, 10/10 needles exact). Pure engine `--profile` (4K chunk) reaches **`7,453 tok/s @ 24K`**, **`7,080 tok/s @ 128K`**, and **`6,545 tok/s @ 256K`**.*

**(b) True 100% Overlapped `2 × 146K` (>128K) Concurrent Decode**

Both slots load distinct ~146K repository contexts first (cold prefill **`6,190.5 / 6,152.6 tok/s`**, `23.60 s / 23.84 s`), then launch `512`-token generation simultaneously:

| Workload | Slot 0 (`~146K` ctx) | Slot 1 (`~146K` ctx) | Aggregate Decode | Behavior |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K Pure Code** (No-Thinking) | **`75.2 tok/s`** | **`113.5 tok/s`** | **`188.7 tok/s`** (`~94.4`/slot) | Near-zero drop vs short-context 2-way (`104.3`/slot) |
| **2 × 146K Prose / Analysis** (No-Thinking) | **`39.9 tok/s`** | **`42.7 tok/s`** | **`82.5 tok/s`** (`~41.3`/slot) | QSA Top-512 sparse + $O(1)$ GDN state |

### 4. Hardware Roofline Ceilings & Utilization Rates (Decode + Prefill · Strict Zero Precision Loss)

> **Roofline Utilization Rate Definition**: `Utilization Rate = Physical Hardware Floor Time / Measured Engine Time × 100%` (closer to `100%` means closer to the physical silicon ceiling). All bounds are computed from the exact **NVIDIA DRIVE Thor-U (`p3960-0010`, `14 SMs @ 1.530 GHz`, `24 MiB L2`, `256-bit LPDDR5X-8533`)** silicon limits:
> - **Memory Bandwidth Ceiling**: **`273.1 GB/s`** theoretical pin limit · **`266.0 GB/s`** measured streaming read peak (`265.7–268.4 GB/s`) · **`0.35 ms`** empty floor for `591` CUDA Graph node transitions.
> - **Blackwell `sm_110a` 5th-Gen Tensor Core Dense Peaks** (`14 SMs × 1.530 GHz`): **BF16 `175.5 TFLOPS`** (ridge `660 FLOPs/Byte`) · **FP8 `351.0 TFLOPS`** (ridge `1,319 FLOPs/Byte`) · **NVFP4 `701.9 TFLOPS`** (ridge **`2,639 FLOPs/Byte`**; 2:4 sparse `1,403.8 TFLOPS`).

#### (a) Pure Decode Hardware Memory-Bandwidth Roofline & Utilization Rate (`--no-dflash`, 26L LoRA, `pos=2K`)

With **native 256-bit `ld/st.global.v8.u32`, 0-ULP deferred GDN `M=4` state writeback, single-wave HC4 (`48/66 regs`), MoE S1 Tensor Core MMA + 336-CTA dynamic queue, 5→2 fused PLE, and 28-CTA parallel argmax**, pure target decode hits the physical LPDDR5X wall across all batch sizes with **zero precision loss**:

| Workload (CUDA Graph / Eager) | Mandatory Traffic / Step (`gdn_M=4`) | Physical Transfer Floor (`266 GB/s` / incl. Graph) | Measured Time & Speed | Effective BW | **Roofline Utilization Rate** (vs Measured BW / `273.1 GB/s` Pin) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **LM Head Standalone (FP8 `248K×2K`)** | `0.509 GB` | `1.91 ms` (pin `1.86 ms`) | **`1.94 ms`** | **`262.4 GB/s`** | **`98.5%`** (pin `96.0%`) | **At physical silicon wall** |
| **`B=1` Solo (CUDA Graph)** | `~3.01 GB` | `11.32 ms` (`+0.35ms` Graph = **`11.67 ms`**) | **`12.87 ms`** (`77.7 tok/s`, Ph0 `12.69 ms`) | **`233.9 GB/s`** (Ph0 `237.2`) | **`90.7%`** (Ph0 **`92.0%`** · pin `85.6% / 86.9%`) | **Near physical ceiling** |
| **Speculative Verify `VERIFY_T8` (`1×8`)** | `~5.46 GB` | `20.53 ms` (pin `19.99 ms`) | **`21.74 ms`** (`368 tok/s`) | **`251.1 GB/s`** | **`94.4%`** (pin `92.0%`) | **At physical silicon wall** |
| **`B=4` Concurrent (CUDA Graph)** | `~4.70 GB` (~28 active experts) | `17.67 ms` (`+0.35ms` Graph = **`18.02 ms`**) | **`18.12 ms`** (`220.8 agg`, `55.2`/slot) | **`259.4 GB/s`** | **`97.5%`** (incl. Graph **`99.4%`** · pin `95.0%`) | **At physical silicon wall** |
| **`B=8` Concurrent (CUDA Graph)** | `~6.25 GB` (~44 active experts, w/ L2 reuse) | `~22.0–22.8 ms` (incl. Graph floor) | **`23.24 ms`** (`344.2 agg`, `43.0`/slot) | **`~260+ GB/s`** | **`~95%–98%`** | **At physical silicon wall**; higher solo speed via DFlash2 |

#### (b) Prefill Component & Whole-Engine Hardware Roofline & Utilization Rate (`--profile`, `8×262K`, 26L LoRA, `v0.3.0`)

Because Thor-U's NVFP4 ridge point is **`2,639 FLOPs/Byte`**, even at `T=4096` prefill simply streaming all 40 layers × 256 NVFP4 experts once from LPDDR5X costs **`18.29 GB / 266 GB/s = 68.7 ms`** (while pure NVFP4 Tensor Core compute takes only `14.7 ms`). Prefill remains predominantly **memory-bandwidth bound**:

| Prefill Component / Stage | Primary Bound | Measured (`--profile`) | Strict Physical Floor (`266 GB/s` / Dense TC) | **Roofline Utilization Rate** | Status & Remaining Zero-Loss Headroom |
| --- | --- | ---: | ---: | ---: | --- |
| **LM Head** (last token FP8) | Memory BW | **`1.98 ms`** | `1.91 ms` | **`96.5%`** | **At physical silicon wall** |
| **MoE40 (`T=2048`, Mode 9)** | Memory BW (`18.29 GB` W + `4.1 GB` act) | **`92.76 ms`** | `84.2 ms` (weights-only `68.7 ms`, compute `7.3 ms`) | **`90.8%`** | **Near physical wall** (`cuBLAS 13.11` Grouped + small-expert `tcgen05`) |
| **MoE40 (`T=4096`, Mode 9)** | Memory BW (W + act + large-expert `gu_buf`) | **`152.56 ms`** | `99.7 ms` (zero-spill ideal) / `~114 ms` (chunked GEMM) | **`65.3%`** (`~75%` practical) | Large experts (`c>48`) spill BF16 `gu_buf`; native fused `tcgen05` SwiGLU could save `~25–35 ms` |
| **Dense FP8 Large GEMMs** (`qkv_4k` / `out_2k`) | Compute / Writeback Ridge | **`23.89 / 5.44 ms`** | `~15.7 / 3.9 ms` (compute only) | **`65.6%–72.0%`** (`~90%+` at ridge) | `v0.3.0` boot-time FP8 autotuner eliminates 13.11 regressions (`230–253 TFLOPS`) |
| **HC4 ×80 (`T=4096`, Mode 17)** | Memory BW (`hyper [4K, 8192] BF16 = 67 MiB`) | **`135.74 ms`** | `55.0 ms` (1-pass ideal) / `95.4 ms` (2-pass Mode 17) | **`40.5%`** (2-pass **`70.3%`**) | 4× wide residual exceeds 24 MiB L2 by ~3×; tighter L2-resident FP8 tiling could save `~30–45 ms` |
| **GDN30 (`T=4096`, Chunk-64 WY)** | L2 / Memory + Serial Recurrence | **`160.21 ms`** | `46.2 ms` (FP8 proj `23.5 ms` + WY stream `22.7 ms`) | **`28.8%`** (proj `~62%`) | **Largest remaining prefill headroom**: `macro_chunks=8` (`~37 MiB > 24 MiB L2`) + 32-head tail wave on 14 SMs; deeper fusion could save `~40–60 ms` |
| **QSA10 (`T=4096`, `24K → 256K`)** | Union KV Read + Exact BF16 Indexer Sort | **`93.79 → 170.00 ms`** | `22.1 → 36.3 ms` (ideal Top-2048 + idx GEMM) | **`23.5% → 21.3%`** (`~50–60%` union-adj.) | G=16 union inflates KV reads + 256K exact BF16 indexer scans 2.68B scores (zero-loss rule forbids lossy FP8 indexing); `~20–30 ms` scheduling/sort headroom |
| **Full Engine `PREFILL_24K` (`T=2048`)** | Mixed | **`288.78 ms` (`7,092 tok/s`)** | `152.4 ms` (`13,438 tok/s`) · 2-pass `172.6 ms` | **`52.8%`** (2-pass **`59.8%`**) | `MoE40` already at `90.8%` |
| **Full Engine `PREFILL_4K_24K` (`T=4096`)** | Mixed | **`549.60 ms` (`7,453 tok/s`)** | `228.9 ms` (`17,894 tok/s`) · 2-pass `269.3 ms` | **`41.6%`** (2-pass **`49.0%`**) | Practical engineering ceiling `~9.5–11K tok/s` (**`~70%–78%`** realized) |
| **Full Engine `PREFILL_4K_128K` (`T=4096`)** | Mixed | **`578.55 ms` (`7,080 tok/s`)** | `235.3 ms` (`17,408 tok/s`) · 2-pass `275.7 ms` | **`40.7%`** (2-pass **`47.7%`**) | Flat long-context scaling |
| **Full Engine `PREFILL_4K_256K` (`T=4096`)** | Mixed | **`625.83 ms` (`6,545 tok/s`)** | `243.1 ms` (`16,849 tok/s`) · 2-pass `283.5 ms` | **`38.8%`** (2-pass **`45.3%`**) | Sustains `6,545 tok/s` at 256K with 100% exact BF16 indexing |

#### (c) Summary of `v0.3.0` Zero-Loss Optimizations

1. **`cuBLAS 13.11.0.59` Hybrid Grouped NVFP4 MoE (Mode 9)**: Automatically activates when `cublasLtGetVersion() >= 130400` — native `sm_110a` grouped `tcgen05.mma.kind::mxf4nvf4.block_scale.block16` for small experts (overlapped with Shared Expert) + zero-sync chunked `cuBLAS 13.11` Grouped NVFP4 GEMM for large experts (`T<3072 -> K=2, st=1, th=56`; `T>=3072 -> K=8, st=2, th=48`). Cuts standalone MoE from `133.38 → 126.05 ms` (`+5.8%`) at `T=2048` and `188.14 → 184.63 ms` (`+1.9%`) at `T=4096`, with automatic Mode 5 fallback on CUDA 13.2.
2. **One-Time Boot-Time FP8 Heuristic Autotuner (~70 ms)**: Benchmarks `cublasLt` FP8 heuristic candidates once at startup (`get_fp8_plan` / `lt_warmup_prefill_plans`) to eliminate datacenter-tile regressions on Thor's 14 SMs (`qkv_4k 28.07 → 23.89 ms`, `pleK_4k 16.50 → 14.36 ms`, `out_2k 7.28 → 5.44 ms`).
3. **Cumulative Zero-Loss Engine Stack (Round 4 Decode + Prefill Waves 1 & 2)**: 0-ULP deferred GDN `M=4` writeback, HC4 Mode 17 8-warp 512-TMEM fusion, QSA 2-CTA/SM 5-warp 2D-TMA exact BF16 indexing, GDN fused `conv_prep_16hk` + 2-CTA/SM `tcgen05` Chunk-64, unified `B=1..8` split static CUDA Graphs, and native lossless BF16 27L Qwen4-VL Vision Encoder.
4. **Self-Contained Offline CUDA 13 + `cuBLAS 13.11` Runtime & Embedded Relative `RPATH`**: `Makefile` auto-detects `./cuda13/` and embeds `DT_RPATH` (`$ORIGIN/../cuda13/...`), paired with GitHub Release `v0.3.0` + `./scripts/setup_cuda13_thor.sh` so even a stock CUDA 12.x DRIVE OS Thor car unit runs at full `v0.3.0` speed with zero OS/driver changes, no `nvcc`/`g++`, and zero `LD_LIBRARY_PATH` setup.

### 5. Native Qwen4-VL Multimodal Vision (100% Lossless BF16 27L ViT)

Enabled by default directly from raw Safetensors (**27-layer BF16 ViT + 2×2 Spatial Merger**, **`851.8 MiB`** VRAM; pass `--no-vision` to disable), featuring 3D interleaved M-RoPE, OpenAI `image_url` (base64/data URI) and Anthropic `image` blocks, and **Q-tiled cuBLAS BF16 Tensor Core** vision attention (**`6.6×–7.1×`** faster on large images):

| Image (`8×262K` + DFlash2 + LoRA, No-Thinking `t=0`) | Total Prompt Tokens | End-to-End TTFT (incl. ViT) | Decode Speed | Quality Check |
| --- | ---: | ---: | ---: | --- |
| **`assets/banner.png`** (high-res banner) | `1,883 tok` | **`3.13 s`** | **`116.4 tok/s`** | Accurate OCR & layout |
| **`assets/benchmarks.png`** (high-res chart grid) | `3,721 tok` | **`12.91 s`** | **`141.6 tok/s`** | Accurate chart extraction |

### 6. Standard Quality Evals & Zero-Compromise Verification

| Evaluation / Check | Measured Result |
| --- | --- |
| **OpenAI HumanEval (164/164 unit tests)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`154 / 164 = 93.90% Pass@1`**, avg **`210.7 tok/s`** |
| **GSM8K (100 problems)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`98 / 100 = 98.0% Exact Match`**, avg **`164.7 tok/s`** |
| **QSA Sparse Indexer Top-512 Recall** (unconditional BF16, zero lossy approximations) | **`100.00%` (512/512)**; `tcgen05` Flash-Sparse-4 V4 accumulates in FP32 TMEM (`max_err = 0.00073`) |
| **`--test-kernels`** (63 `sm_110a` PTX / `tcgen05` / Mode 9 Grouped NVFP4 / 5 ViT self-tests) | **63/63 PASS** on both `cuBLAS 13.11` (Mode 9) and `CUDA 13.2` fallback (Mode 5): `moe_tcgen05_nvfp4 rel_l2=0, max_err=0` |
| **`--test-parity`** (greedy DFlash2 ON vs OFF) & **`--test-batch4`** (`blk=8`) | **100% bit-exact** (`4/4` concurrent slots bit-exact vs solo, **`140.8 agg tok/s` / `2.76 s`**; GDN `M=4` vs `M=1` 0-ULP bit-exact) |
| **`--test-prefix-cache`** (7/7 incl. cross-slot D2D clone & 3-tier eviction) | **7/7 PASS**, `max_logit_diff = 0.000000`, `cos = 1.00000000` |
| **20.9K Multi-Turn Prefix Cache TTFT** | Direct **`3.015 s → 0.098 s` (`30.8×`)** |
| **Live Multi-Hour Claude Code Workload** (`112K–173K` context, 300+ turns) | **`96.8%–99.2%`** cache hit · `pf_p50 = 356–574 ms` · `/health 8 ms` · `0` nvmap/OOM errors |

---

## Thor HugePages Sizing Guide (Required on DRIVE OS)

On DRIVE OS RT kernels (`58.68 GiB` usable unified RAM, `2 MiB` HugePages), `nvmap_page_pool` does not shrink back to host RAM. **Always reserve `vm.nr_hugepages` before running long contexts**:

| Tier | Concurrency × Context | Recommended `vm.nr_hugepages` | GPU Carveout (`2 MiB/page`) | Engine GPU Usage (Weights+FP8 DFlash2+KV) | GPU Free | Recommended `PICO_PLE_CACHE_MB` | Host `MemAvailable` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Lightweight** | `1 × 262,144` | **`16384`** | `32.00 GiB` | `~23.6 GiB` | `~8.4 GiB` | `2048` (default) | `~23 GiB` |
| **Recommended Sweet Spot** | **`4 × 262,144`** (`1.05M` pos) | **`21760`** | **`42.50 GiB`** | **`~32.85 GiB`** (`2 Tip + 4 Anchor`) | **`~7.8 GiB`** | `2048` (default) | **`~13.0 GiB`** |
| **Max Concurrency** | **`8 × 262,144`** (`2.10M` pos) | **`24576`** | **`48.00 GiB`** | **`~46.11 GiB`** (incl. 852 MiB ViT, `1 Tip + 1 Anchor`) | **`1.89 GiB`** (`2.81 GiB` `--no-vision`) | **`1024`** (recommended) | **`~5.7 GiB`** |

```bash
# Reserve HugePages (21760 for 4x262K; 24576 for 8x262K)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
cat /proc/sys/vm/nr_hugepages && free -h
```

---

## Manual Deployment Guide (NVIDIA DRIVE Thor · Stock CUDA 12.x Ready)

> Full autonomous instructions also live in [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md).

### 1. Pull Self-Contained CUDA 13 + `cuBLAS 13.11` Runtime & Python Dependency

Release `v0.3.0` ships a self-contained user-mode runtime bundle (`pico-thor-cuda13-runtime-v0.3.0.tar.gz`, `627 MiB`: CUDA 13.2 compat + `cuBLAS 13.11.0.59` + `libcudart.so.13` + verified prebuilt `sm_110a` binary) — **no OS flashing, no system driver changes, and neither `nvcc` nor `g++` is required**:

```bash
git clone https://github.com/tu95/pico-thor-qwen4.git
cd pico-thor-qwen4

# Download & verify self-contained CUDA 13 + cuBLAS 13.11 runtime + prebuilt binary
./scripts/setup_cuda13_thor.sh
# Optional: add --with-toolkit (extra 73 MiB offline nvcc 13.2) if you have g++ and want to build from source
# ./scripts/setup_cuda13_thor.sh --with-toolkit

pip install -r requirements.txt  # tiktoken (+ Pillow/numpy for multimodal images; zero PyTorch/transformers)
```

*(For air-gapped Thor benches, copy the Release `v0.3.0` tarballs + `SHA256SUMS.txt` and run `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/assets`; set `PICO_GH_MIRROR` if behind a mirror.)*

### 2. Download Raw Hugging Face Safetensors Weights (Zero Conversion)

```bash
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# Optional: Rank-2 orthogonal abliteration LoRA (416 KiB VRAM)
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### 3. Verify & Launch Production `systemd` Service

With the embedded `$ORIGIN/../cuda13` `RPATH` and automatic `./cuda13/` detection in `serve-qwen4.sh`, **no manual `LD_LIBRARY_PATH` is needed**:

```bash
# (Optional, only if you passed --with-toolkit and want to rebuild from source)
# make -j$(nproc)

# 63 kernel tests (incl. Mode 9 Grouped NVFP4 & 5 ViT tests) + 100% bit-exact greedy parity
./build/pico-qwen4 --test-kernels
./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 --test-parity --max-tokens 128

# Reserve HugePages and install production systemd service (default 4x262K sweet spot)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh
```

*(For `8×262K`, pass `PICO_MAX_SLOTS=8 PICO_HUGEPAGES=24576 PICO_PLE_CACHE_MB=1024`; for non-standard Python or extra paths, pass `PICO_PYTHON`, `PICO_EXTRA_PATH`, or `PICO_EXTRA_LD_LIBRARY_PATH`.)*

### 4. API Usage (OpenAI & Claude Code Native)

```bash
# Health check & Prometheus metrics (native pico_qwen4_* + vllm:* compatible by default; set PICO_METRICS_VLLM_COMPAT=0 to disable vllm:* aliases)
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics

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
- **`cuBLAS 13.11` Hybrid Grouped NVFP4 MoE (Mode 9) + Boot-Time FP8 Autotuner (`src/kernels/moe_nvfp4.cu`, `dense.cu`)**: Dynamically detects `cublasLtGetVersion() >= 130400` and selects **Mode 9** — combining native `sm_110a` grouped `tcgen05.mma.kind::mxf4nvf4.block_scale.block16` for small experts (overlapped with Shared Expert) with zero-sync chunked `cuBLAS 13.11` Grouped NVFP4 GEMM for large experts (`T<3072 -> K=2, st=1, th=56`; `T>=3072 -> K=8, st=2, th=48`), falling back seamlessly to Mode 5 on CUDA 13.2. A one-time ~70 ms boot-time FP8 heuristic autotuner eliminates newer cuBLAS datacenter-tile regressions on Thor's 14 SMs.
- **Native Multimodal Vision Encoder (`src/kernels/vision.{cuh,cu}`, `server.py`)**: 27-layer BF16 ViT + 2×2 Spatial Merger + 3D interleaved M-RoPE + Q-tiled cuBLAS BF16 Tensor Core vision attention (`6.6×–7.1×` faster on large images), supporting `VREQ` binary IPC and OpenAI/Anthropic image APIs.
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4 (`src/kernels/qsa.cu`)**: Full FP32 TMEM accumulation, direct zero-hash/zero-sort union builder, unconditional 100% bit-exact BF16 262K sparse indexing; Prefill >32K automatically switches to a 2-CTA/SM 7-warp warp-specialized `tcgen05` BF16 indexer (`N=128` double-buffered + single-pass `idx_k_comp` scan eliminating intermediate score writeback), plus 256-bit `v8` MMA scorer and warp-uniform radix Top-512 selector for 260K decode.
- **Batched/Single-Wave HC4 & Fused Decode (`src/kernels/hc4.cu`, `ple.cu`, `dense.cu`)**: 4-stream batched HC4 prefill; `T=1..64` 1-CTA fused routing, paired `ue4m3x4` decode, `S1` Tensor Core MMA, `336-CTA` dynamic expert queue, single-wave HC4 (`48/66 regs`), 5→2 fused PLE, and 28-CTA parallel argmax.
- **2-Way PLE Userspace Cache + True Overlapped Layer-0 Prefetch (`src/safetensors.cpp`, `src/engine.cu`)**: Streams Layer-1 PLE n-gram rows via `O_DIRECT` + 4 KiB page coalescing at **0 VRAM**, overlapping NVMe I/O with Layer 0.
- **Exact-FP32 GDN (0-ULP `M=4` Deferred Writeback & 2-CTA/SM `tcgen05` Chunk-64) & Production Continuous-Batching Daemon (`src/kernels/gdn.cu`, `src/main.cu`, `server.py`)**: FP32 2-Row `v8.u32` GDN WY-8 + 0-ULP `M=4` deferred state writeback + 2-CTA/SM zero-transpose `tcgen05` inter-chunk & bank-conflict-free Chunk-64 solve prefill; unified `B=1..8` split static CUDA Graphs, batch-adaptive DFlash2 block length, GPU exact Radix Top-K & penalty sampling, cross-slot D2D prefix clone + 3-tier eviction protection, `BREQ`/`VREQ` binary IPC, 4 s SSE keepalives, and instant disconnect cancellation.

---

## Ongoing Optimization & Roadmap (TODO)

- [ ] **Evaluate [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)** (native MTP first-token anchor + parallel DFlash2 block): verified native `mtp.*` weights exist in on-board `Qwen4-35B-A3B-NVFP4`; evaluate AL and throughput gains on Thor.
- [ ] **Evaluate DFlash2 + Compact DDTree verification** (Issue `#3`): explore Thor-friendly compact draft trees (`N=8–12`) compatible with stateful 30L GDN recurrence and MoE DRAM limits.
- [ ] **Evaluate [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)** (latent-space recurrent-depth loop adapter): investigate reasoning quality vs latency trade-offs on Thor.
- [ ] **Multi-hour `4 × 262K` / `8 × 262K` soak testing & multi-slot scheduling tuning**.

---

## Acknowledgements

- Special thanks to **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)** — this project was directly inspired by and built referencing `pico-dgx-ds4`'s pure-CUDA, zero-framework philosophy and engineering design, adapted and deeply optimized for NVIDIA DRIVE Thor (`sm_110a`) and Qwen4-35B-A3B.
- Thanks to [`RadixArk`](https://huggingface.co/RadixArk) for releasing `Qwen4-35B-A3B-NVFP4` and `Qwen4-35B-A3B-Dflash2`, and to [`OpenUncensored`](https://huggingface.co/OpenUncensored) for the optional orthogonal abliteration LoRA.

---

## License

[MIT](LICENSE)
