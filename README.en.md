![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="DEPLOY_AGENT.md">Agent Auto-Deploy Playbook</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.5.0">Release v0.5.0</a>
</p>

# pico-thor-qwen4

A from-scratch, zero-PyTorch, zero-`transformers`, pure CUDA C++ / PTX (`sm_110a`) inference engine and production HTTP server for **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` + Native Lossless BF16 27L Vision Encoder** on **NVIDIA DRIVE Thor** (Blackwell embedded SoC) — loading raw Hugging Face Safetensors directly with **100% bit-exact BF16 sparse indexing**, strict zero-precision-loss NVFP4 execution, up to **`8 × 262K`** static concurrent slots, and **`4 × 262K`** as the recommended production sweet spot.

**What's New in `v0.5.0` (Prefill Wave-5 Full-Stack Zero-Loss Squeeze)**:
- **Zero-SMEM 256-bit `v8` Prep + 2D TMA `tcgen05` NVFP4 MoE + Exact-512 Seed Indexer + 2D-Parallel PLE**: Strictly zero precision loss over NVFP4 (`63/63 --test-kernels`, 11/11 `--test-parity` & 4/4 `--test-batch4` 100% bit-exact, 7/7 `--test-prefix-cache max_logit_diff=0`), breaking past **8,000+ tok/s** on BOTH 2K prefill AND full-256K 4K prefill — **`8,595 tok/s @ 4K/24K` (`+15.3%` vs `v0.3.0`)**, **`8,321 tok/s @ 4K/128K` (`+17.5%`)**, **`8,001 tok/s @ 4K/256K` (`+22.2%`)**, and **`8,054 tok/s @ 2K/24K` (`+13.6%`)**; end-to-end HTTP cold prefill reaches **`7,570 tok/s @ 24K` (`3.11 s`)**, **`7,594 tok/s @ 34K` (`4.48 s`)**, **`6,867 tok/s @ 136K` (`20.22 s`)**, and **`6,366 tok/s @ 256K` (`40.87 s`)** (10/10 exact needles), `2×146K` dual-slot Code hits **`173.5 agg`**, 4-way Code hits **`284.0 agg` (`70.8 tok/s` median)**, and 8-agent Pi Coding hits **`322.2 agg` (`40.1 tok/s` median)**.
- **Zero-Dependency Prometheus `/metrics` + Self-Contained Offline CUDA 13 + `cuBLAS 13.11` Runtime (GitHub Release `v0.5.0`)**: Exports native `pico_qwen4_*` + `vllm:*` compatible metrics; even on a **brand-new stock CUDA 12.x DRIVE OS Thor car unit** (no CUDA 13, no `nvcc`, no `g++`), run `./scripts/setup_cuda13_thor.sh` to install user-mode CUDA 13.2 forward-compat + `cuBLAS 13.11.0.59` + the verified prebuilt `v0.5.0` `sm_110a` binary — zero OS/driver changes, zero `LD_LIBRARY_PATH` setup.

---

## One-Sentence Auto-Deploy (Paste to Your Coding Agent)

Paste this single sentence into **Claude Code / Codex / OpenClaw / Cursor** on any NVIDIA DRIVE Thor machine (including a fresh stock CUDA 12.x car unit) — your agent will fetch [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md), pull the self-contained CUDA 13 + `cuBLAS 13.11` runtime from Release `v0.5.0`, and automatically complete HugePages setup, weight download, lossless verification, and `systemd` deployment:

```text
Read and strictly follow https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md to deploy and verify pico-thor-qwen4 on this NVIDIA DRIVE Thor machine: pull the self-contained CUDA 13 + cuBLAS 13.11 runtime and prebuilt binary from GitHub Release v0.5.0 (no OS/driver changes needed), defaulting to the 4×262K sweet-spot tier (or 8×262K only if I explicitly ask for 8 slots).
```

---

## Benchmarks on NVIDIA DRIVE Thor (`v0.5.0` · Wave-5 Full-Stack 256-bit `v8` + 2D TMA `tcgen05` · 100% Lossless Defaults)

![pico-thor-qwen4 benchmark overview](assets/benchmarks-en.png)

> **Why `4×262K` is the Recommended Production Sweet Spot**: All tables below are measured on the fully loaded **`8×262K` + FP8 DFlash2 + 26L LoRA + 27L BF16 Vision** deployment. At **4-way concurrency**, aggregate throughput already reaches **`283.4–284.0 tok/s`** while keeping per-user speed crisp at **`70.8–71.5 tok/s`** with `~7.8 GiB` GPU and `~13.0 GiB` host RAM headroom. Scaling further to 8-way lifts aggregate throughput to `300–322 tok/s` while halving per-slot experience to `37–40 tok/s`.

### 1. Single-Stream & 4-Way Concurrent Decode (All Sampling Modes, Default FP8 DFlash2 + LoRA + Vision)

| Workload | Output | No-Thinking (`t=0`) | Thinking ON (`t=0`) | Production Stochastic (`temp=1.0, top_k=20, top_p=0.95`) | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| **Solo Code (`code_1x`)** | 320 tok | **`168.8 tok/s`** | **`126.1 tok/s`** | **`144.2 tok/s`** | PASS |
| **Solo Prose (`prose_1x`)** | 320 tok | **`74.7 tok/s`** | **`91.6 tok/s`** | **`75.5 tok/s`** | PASS |
| **Solo JSON (`struct_1x`)** | 320 tok | **`205.3 tok/s`** | **`184.0 tok/s`** | **`200.4 tok/s`** | PASS |
| **4-Way Code (`code_4x`)** | 4×512 / 4×256 | **`226.4 dec`** (`211.2 wall`) | **`197.4 dec`** (`182.3 wall`) | **`222.4 dec`** (`199.9 wall`) | 4/4 PASS |
| **4-Way Prose (`prose_4x`)** | 4×320 tok | **`175.0 dec`** (`162.3 wall`, `43.6`/slot) | — | — | 4/4 PASS |
| **4-Way JSON (`struct_4x`)** | 4×256 tok | **`348.1 dec`** (`320.8 wall`) | **`255.9 dec`** (`227.1 wall`) | **`316.8 dec`** (`292.0 wall`) | 4/4 PASS |

### 2. High-Concurrency Code & Realistic Pi Coding Agent (Isolated `8×262K`)

**(a) Pure Code Concurrency (`512` output tokens/slot, `temp=0.0`)**

| Concurrency | Mode | Aggregate Decode (`tok/s`) | End-to-End Wall (`tok/s`) | Per-Slot Median (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2-way** | No-Thinking | **`216.3`** | `205.0` | **`108.1`** | `0.17 s` |
| **4-way (Sweet Spot)** | No-Thinking | **`284.0`** | `258.2` | **`70.8`** | `0.28 s` |
| **6-way** | No-Thinking | **`258.3`** | `245.3` | **`42.8`** | `0.40 s` |
| **8-way** | No-Thinking | **`300.4`** | `272.5` | **`37.1`** | `0.49 s` |
| **4 / 6 / 8-way** | Thinking ON | **`212.8 / 223.6 / 246.1`** | `202.3 / 208.5 / 228.6` | **`53.4 / 36.1 / 30.5`** | `0.27–0.42 s` |
| **8-way JSON** | No-Thinking (`256 tok`) | **`438.6`** | `393.9` | **`55.1`** | `0.36 s` |

**(b) Realistic Multi-Turn Pi Coding Agent (`~26K` repo context + 6 tool schemas per agent)**

Turn 1 validates 100% tool calling (`4/4`, `6/6`, `8/8`); Turn 2 hits **`99.76%–99.77%`** GPU prefix cache and streams `512` tokens of complete C++20 patches & unit tests:

| Concurrent Agents | Sampling Mode | Prefix Cache Hit | TTFT p50 | Aggregate Decode (`tok/s`) | Per-Agent Median (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agents (Sweet Spot)** | Greedy / No-Thinking | `99.76%` | **`0.31 s`** | **`283.4`** | **`71.5`** |
| **6 Agents** | Greedy / No-Thinking | `99.76%` | **`0.41 s`** | **`290.4`** | **`48.1`** |
| **8 Agents** | Greedy / No-Thinking | `99.76%` | **`0.54 s`** | **`322.2`** | **`40.1`** |
| **8 Agents (Prod)** | `temp=0.6` / Thinking ON | `99.77%` | **`0.51 s`** | **`219.6`** | **`27.7`** |

### 3. Full-Range Cold Prefill (`24K → 256K`) & `2 × 146K` Concurrent Decode

**(a) Single-Stream Cold Prefill + Long-Context Decode (100% Exact BF16 Indexer, `cached=0`)**

| Context Tier | Prompt Tokens | Cold Prefill (`tok/s`) | Cold TTFT | No-Thinking Decode | Thinking Decode | Needle Check (Off/On) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`24K`** | `23,526 tok` | **`7,047.0 tok/s`** (Think **`7,569.6`**) | **`3.34 s`** (Think **`3.11 s`**) | **`83.5 tok/s`** | **`90.1 tok/s`** | 2/2 exact |
| **`34K`** | `34,036 tok` | **`7,593.5 tok/s`** | **`4.48 s`** | **`95.3 tok/s`** | **`97.5 tok/s`** | 2/2 exact |
| **`136K`** | `138,866 tok` | **`6,866.6 tok/s`** | **`20.22 s`** | **`84.5 tok/s`** | **`93.0 tok/s`** | 2/2 exact |
| **`205K`** | `208,798 tok` | **`6,559.8 tok/s`** | **`31.83 s`** | **`79.1 tok/s`** | **`77.5 tok/s`** | 2/2 exact |
| **`256K`** | `260,191 tok` | **`6,365.9 tok/s`** | **`40.87 s`** | **`79.4 tok/s`** | **`77.3 tok/s`** | 2/2 exact |

*Note: Table above is end-to-end live HTTP (incl. tokenization, IPC, and first-token decode; with Thinking ON: `24K` `7,569.6 tok/s / 3.11 s`, `34K` `7,430.6 / 4.58 s`, `136K` `6,787.9 / 20.46 s`, `205K` `6,514.2 / 32.05 s`, `256K` `6,342.7 / 41.02 s`, 10/10 needles exact). Pure engine `--profile` (4K chunk) reaches **`8,595 tok/s @ 24K`**, **`8,321 tok/s @ 128K`**, and **`8,001 tok/s @ 256K`** (`8,054 tok/s @ 2K/24K`).*

**(b) True 100% Overlapped `2 × 146K` (>128K) Concurrent Decode**

Both slots load distinct ~146K repository contexts first (cold prefill **`6,868.6 / 6,817.1 tok/s`**, **`21.27 s / 21.51 s`**, **`+11.2%`** vs `v0.3.0`), then launch `512`-token generation simultaneously:

| Workload | Slot 0 (`~146K` ctx) | Slot 1 (`~146K` ctx) | Aggregate Decode | Behavior |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K Pure Code** (No-Thinking) | **`67.0 tok/s`** | **`106.5 tok/s`** | **`173.5 tok/s`** (`~86.8`/slot) | High dual-slot throughput at 146K context |
| **2 × 146K Prose / Analysis** (No-Thinking) | **`40.1 tok/s`** | **`47.0 tok/s`** | **`87.0 tok/s`** (`~43.5`/slot) | QSA Top-512 sparse + $O(1)$ GDN state |

### 4. Hardware Roofline Ceilings & Utilization Rates (Decode + Prefill · Strict Zero Precision Loss)

> **Roofline Utilization Rate Definition**: `Utilization Rate = Physical Hardware Floor Time / Measured Engine Time × 100%` (closer to `100%` means closer to the physical silicon ceiling). All bounds are computed from the exact **NVIDIA DRIVE Thor-U (`p3960-0010`, `14 SMs @ 1.530 GHz`, `24 MiB L2`, `256-bit LPDDR5X-8533`)** silicon limits:
> - **Memory Bandwidth Ceiling**: **`273.1 GB/s`** theoretical pin limit · **`266.0 GB/s`** measured streaming read peak (`265.7–268.4 GB/s`) · **`0.35 ms`** empty floor for `591` CUDA Graph node transitions.
> - **Blackwell `sm_110a` 5th-Gen Tensor Core Dense Peaks** (`14 SMs × 1.530 GHz`): **BF16 `175.5 TFLOPS`** (ridge `660 FLOPs/Byte`) · **FP8 `351.0 TFLOPS`** (ridge `1,319 FLOPs/Byte`) · **NVFP4 `701.9 TFLOPS`** (ridge **`2,639 FLOPs/Byte`**; 2:4 sparse `1,403.8 TFLOPS`).

#### (a) Pure Decode Hardware Memory-Bandwidth Roofline & Utilization Rate (`--no-dflash`, 26L LoRA, `pos=2K`)

With **native 256-bit `ld/st.global.v8.u32`, 0-ULP deferred GDN `M=4` state writeback, single-wave HC4 (`48/66 regs`), MoE S1 Tensor Core MMA + 336-CTA dynamic queue, 5→2 fused PLE, and 28-CTA parallel argmax**, pure target decode hits the physical LPDDR5X wall across all batch sizes with **zero precision loss**:

| Workload (CUDA Graph / Eager) | Mandatory Traffic / Step (`gdn_M=4`) | Physical Transfer Floor (`266 GB/s` / incl. Graph) | Measured Time & Speed | Effective BW | **Roofline Utilization Rate** (vs Measured BW / `273.1 GB/s` Pin) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **LM Head Standalone (FP8 `248K×2K`)** | `0.509 GB` | `1.91 ms` (pin `1.86 ms`) | **`1.93 ms`** | **`263.7 GB/s`** | **`99.0%`** (pin `96.4%`) | **At physical silicon wall** |
| **`B=1` Solo (CUDA Graph)** | `~3.01 GB` | `11.32 ms` (`+0.35ms` Graph = **`11.67 ms`**) | **`12.87 ms`** (`77.7 tok/s`, Ph0 `12.68 ms`) | **`233.9 GB/s`** (Ph0 `237.4`) | **`90.7%`** (Ph0 **`92.0%`** · pin `85.6% / 86.9%`) | **Near physical ceiling** |
| **Speculative Verify `VERIFY_T8` (`1×8`)** | `~5.46 GB` | `20.53 ms` (pin `19.99 ms`) | **`21.74 ms`** (`368 tok/s`) | **`251.1 GB/s`** | **`94.4%`** (pin `92.0%`) | **At physical silicon wall** |
| **`B=4` Concurrent (CUDA Graph)** | `~4.70 GB` (~28 active experts) | `17.67 ms` (`+0.35ms` Graph = **`18.02 ms`**) | **`18.10 ms`** (`221.0 agg`, `55.3`/slot) | **`259.7 GB/s`** | **`97.6%`** (incl. Graph **`99.6%`** · pin `95.1%`) | **At physical silicon wall** |
| **`B=8` Concurrent (CUDA Graph)** | `~6.25 GB` (~44 active experts, w/ L2 reuse) | `~22.0–22.8 ms` (incl. Graph floor) | **`23.31 ms`** (`343.3 agg`, `42.9`/slot) | **`~260+ GB/s`** | **`~95%–98%`** | **At physical silicon wall**; higher solo speed via DFlash2 |

#### (b) Prefill Component & Whole-Engine Hardware Roofline & Utilization Rate (`--profile`, `8×262K`, 26L LoRA, `v0.5.0`)

Because Thor-U's NVFP4 ridge point is **`2,639 FLOPs/Byte`**, even at `T=4096` prefill simply streaming all 40 layers × 256 NVFP4 experts once from LPDDR5X costs **`18.29 GB / 266 GB/s = 68.7 ms`** (while pure NVFP4 Tensor Core compute takes only `14.7 ms`). Prefill remains predominantly **memory-bandwidth bound**:

| Prefill Component / Stage | Primary Bound | Measured (`--profile`) | Strict Physical Floor (`266 GB/s` / Dense TC) | **Roofline Utilization Rate** | Status & Optimization Progress |
| --- | --- | ---: | ---: | ---: | --- |
| **LM Head** (last token FP8) | Memory BW | **`1.97 ms`** | `1.91 ms` | **`97.0%`** | **At physical silicon wall** |
| **PLE** (Layer-1 dilated conv + gate) | Memory BW | **`3.32 ms`** (2K `1.62 ms`) | `~2.15 ms` | **`64.8%`** | Eliminated `128 MiB` `scratch_gated` traffic + 2D-parallel `v8` (`-30.4%`) |
| **MoE40 (`T=2048`, Mode 9)** | Memory BW (`18.29 GB` W + `4.1 GB` act) | **`89.57–90.15 ms`** | `84.2 ms` (weights-only `68.7 ms`, compute `7.3 ms`) | **`93.8%`** | **At physical wall** (2D TMA `tcgen05` + L2-hot chunk gather + `th=160`) |
| **MoE40 (`T=4096`, Mode 9)** | Memory BW (W + act + large-expert `gu_buf`) | **`147.28–147.55 ms`** | `99.7 ms` (zero-spill ideal) / `~114 ms` (chunked GEMM) | **`67.6%`** (**`~77%`** practical) | 2D TMA `gu_tma_mp4/mp2` + `dn_tma_mp4` + `combine_v8` (`-2.0 ms`) |
| **Dense FP8 Large GEMMs** (`qkv_4k` / `out_2k`) | Compute / Writeback Ridge | **`23.89 / 5.44 ms`** | `~15.7 / 3.9 ms` (compute only) | **`65.6%–72.0%`** (`~90%+` at ridge) | Boot-time FP8/BF16 autotuning + full 256-bit `v8` quant/scale/dequant |
| **HC4 ×80 (`T=4096`, Single-Wave v3)** | Memory BW (`hyper [4K, 8192] BF16 = 67 MiB`) | **`123.50–123.57 ms`** | `55.0 ms` (1-pass ideal) / `95.4 ms` (2-pass model) | **`44.5%`** (2-pass **`77.2%`**) | 14-SM double-buffered TMEM + 256-bit `v8` + hoisted 4× loads (`-12.2 ms` total) |
| **GDN30 (`T=4096`, Single-Wave Chunk-64)** | L2 / Memory + Serial Recurrence | **`132.81–132.84 ms`** | `46.2 ms` (FP8 proj `23.5 ms` + WY stream `22.7 ms`) | **`34.8%`** (proj `~62%`) | 67-row `v8_cs` conv-prep + stacked `W=Tk@K` + 32 quarter-warp `v8` unpack (`-27.4 ms` total) |
| **QSA10 (`T=4096`, `24K → 256K`)** | Union KV Read + Exact BF16 Indexer Sort | **`66.86 → 102.56 ms`** | `22.1 → 36.3 ms` (ideal Top-2048 + idx GEMM) | **`33.1% → 35.4%`** (**`~82%–88%`** union-adj.) | 4× zero-SMEM `v8` prep + exact-512 seed + 0-rewrite `min_key` (`-67.4 ms` @ 256K vs `v0.3.0`) |
| **Full Engine `PREFILL_24K` (`T=2048`)** | Mixed | **`254.28 ms` (`8,054 tok/s`)** | `152.4 ms` (`13,438 tok/s`) · 2-pass `172.6 ms` | **`59.9%`** (2-pass **`67.9%`**) | **`-10.1 ms`** vs `v0.4.0`, **`+13.6%`** vs `v0.3.0`; first 2K past **`8K`** |
| **Full Engine `PREFILL_4K_24K` (`T=4096`)** | Mixed | **`476.55 ms` (`8,595 tok/s`)** | `228.9 ms` (`17,894 tok/s`) · 2-pass `269.3 ms` | **`48.0%`** (2-pass **`56.5%`**) | **`-19.7 ms`** vs `v0.4.0`, **`+15.3%`** vs `v0.3.0`; near `8.6K tok/s` |
| **Full Engine `PREFILL_4K_128K` (`T=4096`)** | Mixed | **`492.23 ms` (`8,321 tok/s`)** | `235.3 ms` (`17,408 tok/s`) · 2-pass `275.7 ms` | **`47.8%`** (2-pass **`56.0%`**) | **`-18.4 ms`** vs `v0.4.0`, **`+17.5%`** vs `v0.3.0`; `8.3K+` at 128K |
| **Full Engine `PREFILL_4K_256K` (`T=4096`)** | Mixed | **`511.94 ms` (`8,001 tok/s`)** | `243.1 ms` (`16,849 tok/s`) · 2-pass `283.5 ms` | **`47.5%`** (2-pass **`55.4%`**) | **`-18.2 ms`** vs `v0.4.0`, **`+22.2%`** vs `v0.3.0`; **full-256K past `8K`** |

#### (c) Summary of `v0.5.0` (Prefill Wave-5) Zero-Loss Optimizations

1. **QSA10 Zero-SMEM 256-bit `v8` Prep + Exact Top-512 First-Pass Pruning (`-11.86 / -12.02 / -11.57 ms @ 4K`)**: Rewrites all 4 prefill prep kernels (`k_qsa_q_norm_rope_v8`, `k_qsa_kv_norm_rope_store_v8`, `k_qsa_idx_q_norm_rope_v8`, `k_qsa_idx_k_compress_prefill_v8`) to 0-SMEM, 0-barrier, 0-spill 256-bit `v8`; tightens `kQsaIdxTc05FirstG=512` (exact seed under smallest-`g_abs` tie-breaking) with a zero-rewrite `min_key` Fast Path 3 in `k_qsa_idx_compact_run` (100% bit-exact Top-512).
2. **GDN30 67-Row `v8_cs` Conv-Prep + Stacked `W = Tk_pair @ K` + 32 Quarter-Warp `v8` Unpack (`-3.15 ms @ 4K`)**: `k_gdn_conv_prep_fused_v3` (0 spills) eliminates `buf_K_beta_g` writes; `k_gdn_chunk64_kkqk_solve_fused<true>` stacks `W` projection; `k_gdn_chunk64_unpack_32w_v8` vectorizes gated-RMSNorm unpack to 32 quarter-warps/CTA at 256-bit width.
3. **MoE40 2D TMA `tcgen05` NVFP4 + L2-Hot Chunk Gather + Mode 9 Tuning (`-2.0 ms @ 4K` / `-1.9 ms @ 2K`, `rel_l2=0`)**: Adds 3 zero-spill 2D TMA `tcgen05` NVFP4 grouped kernels (`gu_tma_mp4`, `gu_tma_mp2`, `dn_tma_mp4`), L2-resident per-chunk gather (`k_moe_gather_chunk_nvfp4_v8`), Mode 9 `moe_hybrid_thresh=160`, and `k_moe_gather_combine_shared_v8` (pushing 2K MoE to **`93.8%`** Roofline).
4. **PLE 128 MiB Traffic Elimination + 2D-Parallel `v8` Dilated Conv (`-1.45 ms @ 4K`, `-30.4%`)**: `k_ple_gate_and_norm_v8` caches `V[t]` across all 4 streams and stores only `64 KiB` `gate_sig` (eliminating `128 MiB` `scratch_gated` DRAM traffic); `k_ple_dilated_conv_add_v8` replaces the 4,096-step serial scalar loop with a 2D-parallel 3-phase modulo-3 register window + `16 KiB` bank-free SMEM `conv_w` (0 spills).
5. **Full-Stack Dense FP8 256-bit `v8` Helpers + Hoisted HC4 Loads (`-0.51 ms` HC4 + cross-bucket wins)**: Upgrades `k_amax_bf16_v8`, `k_bf16_to_fp8_v8` (16B `uint4` store), `k_apply_col_scale_bf16_v8`, and `k_dequant_fp8_to_bf16_v8`; retains zero-dependency Prometheus `/metrics` and self-contained offline CUDA 13 + `cuBLAS 13.11` tarballs (Release `v0.5.0`).

### 5. Native Qwen4-VL Multimodal Vision (100% Lossless BF16 27L ViT)

Enabled by default directly from raw Safetensors (**27-layer BF16 ViT + 2×2 Spatial Merger**, **`851.8 MiB`** VRAM; pass `--no-vision` to disable), featuring 3D interleaved M-RoPE, OpenAI `image_url` (base64/data URI) and Anthropic `image` blocks, and **Q-tiled cuBLAS BF16 Tensor Core** vision attention (**`6.6×–7.1×`** faster on large images):

| Image (`8×262K` + DFlash2 + LoRA, No-Thinking `t=0`) | Total Prompt Tokens | End-to-End TTFT (incl. ViT) | Decode Speed | Quality Check |
| --- | ---: | ---: | ---: | --- |
| **`assets/banner.png`** (high-res banner) | `1,883 tok` | **`3.11 s`** | **`134.4 tok/s`** | Accurate OCR & layout |
| **`assets/benchmarks.png`** (high-res chart grid) | `3,721 tok` | **`12.95 s`** | **`143.6 tok/s`** | Accurate chart extraction |

### 6. Standard Quality Evals & Zero-Compromise Verification

| Evaluation / Check | Measured Result |
| --- | --- |
| **OpenAI HumanEval (164/164 unit tests)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`154 / 164 = 93.90% Pass@1`**, avg **`216.4 tok/s`** |
| **GSM8K (100 problems)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`97 / 100 = 97.0% Exact Match`**, avg **`170.2 tok/s`** |
| **QSA Sparse Indexer Top-512 Recall** (unconditional BF16, zero lossy approximations) | **`100.00%` (512/512)**; `tcgen05` Flash-Sparse-4 V4 accumulates in FP32 TMEM (`max_err = 0.00073`) |
| **`--test-kernels`** (63 `sm_110a` PTX / `tcgen05` / Mode 9 Grouped NVFP4 / 5 ViT self-tests) | **63/63 PASS** in empty `env -i` sandbox: `moe_tcgen05_nvfp4 rel_l2=0, max_err=0`, `qsa_indexer_tiled` 100% bit-exact |
| **`--test-parity`** (greedy DFlash2 ON vs OFF) & **`--test-batch4`** (`blk=8`) | **100% bit-exact** (11/11 solo & `4/4` concurrent slots bit-exact; GDN `M=4` vs `M=1` 0-ULP bit-exact) |
| **`--test-prefix-cache`** (7 cross-slot D2D clone & 3-tier eviction checks) | **7/7 PASS**, `max_logit_diff = 0.000000`, `cos = 1.00000000` |
| **20.9K Multi-Turn Prefix Cache TTFT** | Direct **`2.714 s → 0.097 s` (`27.9×`)** |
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

Release `v0.5.0` ships a self-contained user-mode runtime bundle (`pico-thor-cuda13-runtime-v0.5.0.tar.gz`, `~627 MiB`: CUDA 13.2 compat + `cuBLAS 13.11.0.59` + `libcudart.so.13` + verified prebuilt `v0.5.0` `sm_110a` binary) — **no OS flashing, no system driver changes, and neither `nvcc` nor `g++` is required**:

```bash
git clone https://github.com/tu95/pico-thor-qwen4.git
cd pico-thor-qwen4

# Download & verify self-contained CUDA 13 + cuBLAS 13.11 runtime + prebuilt binary
./scripts/setup_cuda13_thor.sh
# Optional: add --with-toolkit (extra 73 MiB offline nvcc 13.2) if you have g++ and want to build from source
# ./scripts/setup_cuda13_thor.sh --with-toolkit

pip install -r requirements.txt  # tiktoken (+ Pillow/numpy for multimodal images; zero PyTorch/transformers)
```

*(For air-gapped Thor benches, copy the Release `v0.5.0` tarballs + `SHA256SUMS.txt` and run `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/assets`; set `PICO_GH_MIRROR` if behind a mirror.)*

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
- **`cuBLAS 13.11` Hybrid Grouped NVFP4 MoE (Mode 9) + 2D TMA `tcgen05` + Boot-Time Autotuner (`src/kernels/moe_nvfp4.cu`, `dense.cu`)**: Dynamically detects `cublasLtGetVersion() >= 130400` and selects **Mode 9** — combining 2D TMA 8-stage `164–177 KiB` SMEM native `sm_110a` grouped `tcgen05.mma.kind::mxf4nvf4.block_scale.block16` for small experts (overlapped with Shared Expert) with L2-hot chunk gather + zero-sync chunked `cuBLAS 13.11` Grouped NVFP4 GEMM for large experts (`th=160`) and `combine_v8`, falling back seamlessly to Mode 5 on CUDA 13.2, paired with boot-time FP8 & BF16 heuristic autotuning.
- **Native Multimodal Vision Encoder (`src/kernels/vision.{cuh,cu}`, `server.py`)**: 27-layer BF16 ViT + 2×2 Spatial Merger + 3D interleaved M-RoPE + Q-tiled cuBLAS BF16 Tensor Core vision attention (`6.6×–7.1×` faster on large images), supporting `VREQ` binary IPC and OpenAI/Anthropic image APIs.
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4 (`src/kernels/qsa.cu`)**: Full FP32 TMEM accumulation, direct zero-hash/zero-sort union builder, unconditional 100% bit-exact BF16 262K sparse indexing; prefill combines zero-SMEM 256-bit `v8` prep with a 10-warp 3-stage TMA + back-to-back `tcgen05` exact BF16 indexer (exact-512 first-pass seed + 0-rewrite `min_key` Fast Path 3 + single-pass `keep_mask` exact compaction, cutting `67.4 ms` at 256K vs `v0.3.0`), plus 256-bit `v8` MMA scorer and warp-uniform radix Top-512 selector for 260K decode.
- **Single-Wave 14-SM Double-Buffered TMEM HC4 + 2D-Parallel `v8` PLE & Fused Decode (`src/kernels/hc4.cu`, `ple.cu`, `dense.cu`)**: `k_hc4_up_mix_tcgen05_v3` splits 512 TMEM cols into two 256-col ping-pong buffers for 100% MMA/epilogue overlap with XOR-swizzled 256-bit `v8` writeback (0 spills); PLE eliminates `128 MiB` `scratch_gated` round-trips and replaces the 4,096-step serial loop with a 2D-parallel `v8` dilated conv; all Dense FP8 helper kernels run at 256-bit `v8` width; `T=1..64` 1-CTA fused routing, `S1` Tensor Core MMA, `336-CTA` dynamic expert queue, single-wave HC4 (`48/66 regs`), 5→2 fused PLE, and 28-CTA parallel argmax.
- **2-Way PLE Userspace Cache + True Overlapped Layer-0 Prefetch (`src/safetensors.cpp`, `src/engine.cu`)**: Streams Layer-1 PLE n-gram rows via `O_DIRECT` + 4 KiB page coalescing at **0 VRAM**, overlapping NVMe I/O with Layer 0.
- **Exact-FP32 GDN (0-ULP `M=4` Deferred Writeback & Single-Wave 14-SM `tcgen05` Chunk-64) & Production Continuous-Batching Daemon (`src/kernels/gdn.cu`, `src/main.cu`, `server.py`, `metrics.py`)**: FP32 2-Row `v8.u32` GDN WY-8 + 0-ULP `M=4` deferred state writeback + 67-row 256-bit `v8_cs` fused conv-prep + stacked `W=Tk@K` + single-wave 14-SM 2.5-head persistent `tcgen05` inter-chunk (`512/512` TMEM, `20 MiB` L2-fit working set) + 32 quarter-warp `v8` unpack; unified `B=1..8` split static CUDA Graphs, batch-adaptive DFlash2 block length, GPU exact Radix Top-K & penalty sampling, cross-slot D2D prefix clone + 3-tier eviction protection, `BREQ`/`VREQ` binary IPC, zero-dependency Prometheus `/metrics`, 4 s SSE keepalives, and instant disconnect cancellation.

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
