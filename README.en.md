![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="DEPLOY_AGENT.md">Agent Auto-Deploy Playbook</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.4.0">Release v0.4.0</a>
</p>

# pico-thor-qwen4

A from-scratch, zero-PyTorch, zero-`transformers`, pure CUDA C++ / PTX (`sm_110a`) inference engine and production HTTP server for **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` + Native Lossless BF16 27L Vision Encoder** on **NVIDIA DRIVE Thor** (Blackwell embedded SoC) — loading raw Hugging Face Safetensors directly with **100% bit-exact BF16 sparse indexing**, strict zero-precision-loss NVFP4 execution, up to **`8 × 262K`** static concurrent slots, and **`4 × 262K`** as the recommended production sweet spot.

**What's New in `v0.4.0` (Prefill Wave-3 + Wave-4 Zero-Loss Squeeze)**:
- **Single-Wave 14-SM Persistent `tcgen05` GDN / HC4 + 10-Warp 3-Stage TMA QSA Indexer + 8-Stage Deep-Prefetch MoE**: Strictly zero precision loss over NVFP4 (`63/63 --test-kernels`, 100% bit-exact `--test-parity` & `--test-batch4`, `--test-prefix-cache max_logit_diff=0`), breaking past **8,000+ tok/s** pure-engine `4K` prefill — **`8,254 tok/s @ 24K` (`+10.7%`)**, **`8,021 tok/s @ 128K` (`+13.3%`)**, and **`7,726 tok/s @ 256K` (`+18.0%`)**; end-to-end HTTP cold prefill reaches **`7,357 tok/s @ 34K`**, **`6,715 tok/s @ 136K`**, and **`6,238 tok/s @ 256K`** (`41.71 s` TTFT, 10/10 exact needles), `20.9K` prefix cache hits **`35.2×`** speedup, 4-way Code hits **`283.7 agg` (`70.5 tok/s` median)**, 8-way Code **`305.1 agg`**, and 4-agent Pi Coding **`285.0 agg` (`71.5 tok/s` median)**.
- **Zero-Dependency Prometheus `/metrics` + Self-Contained Offline CUDA 13 + `cuBLAS 13.11` Runtime (GitHub Release `v0.4.0`)**: Exports native `pico_qwen4_*` + `vllm:*` compatible metrics; even on a **brand-new stock CUDA 12.x DRIVE OS Thor car unit** (no CUDA 13, no `nvcc`, no `g++`), run `./scripts/setup_cuda13_thor.sh` to install user-mode CUDA 13.2 forward-compat + `cuBLAS 13.11.0.59` + the verified prebuilt `v0.4.0` `sm_110a` binary — zero OS/driver changes, zero `LD_LIBRARY_PATH` setup.

---

## One-Sentence Auto-Deploy (Paste to Your Coding Agent)

Paste this single sentence into **Claude Code / Codex / OpenClaw / Cursor** on any NVIDIA DRIVE Thor machine (including a fresh stock CUDA 12.x car unit) — your agent will fetch [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md), pull the self-contained CUDA 13 + `cuBLAS 13.11` runtime from Release `v0.4.0`, and automatically complete HugePages setup, weight download, lossless verification, and `systemd` deployment:

```text
Read and strictly follow https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md to deploy and verify pico-thor-qwen4 on this NVIDIA DRIVE Thor machine: pull the self-contained CUDA 13 + cuBLAS 13.11 runtime and prebuilt binary from GitHub Release v0.4.0 (no OS/driver changes needed), defaulting to the 4×262K sweet-spot tier (or 8×262K only if I explicitly ask for 8 slots).
```

---

## Benchmarks on NVIDIA DRIVE Thor (`v0.4.0` · Single-Wave `tcgen05` Prefill + `cuBLAS 13.11` Mode 9 · 100% Lossless Defaults)

![pico-thor-qwen4 benchmark overview](assets/benchmarks-en.png)

> **Why `4×262K` is the Recommended Production Sweet Spot**: All tables below are measured on the fully loaded **`8×262K` + FP8 DFlash2 + 26L LoRA + 27L BF16 Vision** deployment. At **4-way concurrency**, aggregate throughput already reaches **`283.7–285.0 tok/s`** while keeping per-user speed crisp at **`70.5–71.5 tok/s`** with `~7.8 GiB` GPU and `~13.0 GiB` host RAM headroom. Scaling further to 8-way lifts aggregate throughput to `305–316 tok/s` while halving per-slot experience to `38–40 tok/s`.

### 1. Single-Stream & 4-Way Concurrent Decode (All Sampling Modes, Default FP8 DFlash2 + LoRA + Vision)

| Workload | Output | No-Thinking (`t=0`) | Thinking ON (`t=0`) | Production Stochastic (`temp=1.0, top_k=20, top_p=0.95`) | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| **Solo Code (`code_1x`)** | 320 tok | **`166.5 tok/s`** | **`113.8 tok/s`** | **`143.3 tok/s`** | PASS |
| **Solo Prose (`prose_1x`)** | 320 tok | **`86.6 tok/s`** | **`78.4 tok/s`** | **`72.0 tok/s`** | PASS |
| **Solo JSON (`struct_1x`)** | 320 tok | **`196.1 tok/s`** | **`198.1 tok/s`** | **`203.2 tok/s`** | PASS |
| **4-Way Code (`code_4x`)** | 4×512 / 4×256 | **`222.4 dec`** (`203.9 wall`) | **`201.3 dec`** (`188.3 wall`) | **`206.2 dec`** (`186.3 wall`) | 4/4 PASS |
| **4-Way Prose (`prose_4x`)** | 4×320 tok | **`178.8 dec`** (`167.6 wall`, `44.6`/slot) | — | — | 4/4 PASS |
| **4-Way JSON (`struct_4x`)** | 4×256 tok | **`322.2 dec`** (`297.9 wall`) | **`274.5 dec`** (`247.8 wall`) | **`315.1 dec`** (`280.0 wall`) | 4/4 PASS |

### 2. High-Concurrency Code & Realistic Pi Coding Agent (Isolated `8×262K`)

**(a) Pure Code Concurrency (`512` output tokens/slot, `temp=0.0`)**

| Concurrency | Mode | Aggregate Decode (`tok/s`) | End-to-End Wall (`tok/s`) | Per-Slot Median (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2-way** | No-Thinking | **`229.7`** | `207.0` | **`114.9`** | `0.16 s` |
| **4-way (Sweet Spot)** | No-Thinking | **`283.7`** | `263.7` | **`70.5`** | `0.30 s` |
| **6-way** | No-Thinking | **`260.0`** | `236.5` | **`43.0`** | `0.38 s` |
| **8-way** | No-Thinking | **`305.1`** | `279.6` | **`38.6`** | `0.49 s` |
| **4 / 6 / 8-way** | Thinking ON | **`216.9 / 230.7 / 247.4`** | `204.0 / 214.3 / 233.4` | **`54.6 / 37.9 / 30.5`** | `0.25–0.46 s` |
| **8-way JSON** | No-Thinking (`256 tok`) | **`440.9`** | `403.7` | **`54.8`** | `0.34 s` |

**(b) Realistic Multi-Turn Pi Coding Agent (`~26K` repo context + 6 tool schemas per agent)**

Turn 1 validates 100% tool calling (`4/4`, `6/6`, `8/8`); Turn 2 hits **`99.76%–99.77%`** GPU prefix cache and streams `512` tokens of complete C++20 patches & unit tests:

| Concurrent Agents | Sampling Mode | Prefix Cache Hit | TTFT p50 | Aggregate Decode (`tok/s`) | Per-Agent Median (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agents (Sweet Spot)** | Greedy / No-Thinking | `99.76%` | **`0.33 s`** | **`285.0`** | **`71.5`** |
| **6 Agents** | Greedy / No-Thinking | `99.76%` | **`0.42 s`** | **`287.9`** | **`47.5`** |
| **8 Agents** | Greedy / No-Thinking | `99.76%` | **`0.51 s`** | **`316.4`** | **`39.6`** |
| **8 Agents (Prod)** | `temp=0.6` / Thinking ON | `99.77%` | **`0.52 s`** | **`221.7`** | **`27.7`** |

### 3. Full-Range Cold Prefill (`24K → 256K`) & `2 × 146K` Concurrent Decode

**(a) Single-Stream Cold Prefill + Long-Context Decode (100% Exact BF16 Indexer, `cached=0`)**

| Context Tier | Prompt Tokens | Cold Prefill (`tok/s`) | Cold TTFT | No-Thinking Decode | Thinking Decode | Needle Check (Off/On) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`24K`** | `23,526 tok` | **`7,099.9 tok/s`** (Think **`7,348.0`**) | **`3.31 s`** (Think **`3.20 s`**) | **`70.7 tok/s`** | **`101.4 tok/s`** | 2/2 exact |
| **`34K`** | `34,038 tok` | **`7,356.5 tok/s`** | **`4.63 s`** | **`84.9 tok/s`** | **`90.5 tok/s`** | 2/2 exact |
| **`136K`** | `138,865 tok` | **`6,714.9 tok/s`** | **`20.68 s`** | **`73.1 tok/s`** | **`113.6 tok/s`** | 2/2 exact |
| **`205K`** | `208,799 tok` | **`6,419.0 tok/s`** | **`32.53 s`** | **`79.4 tok/s`** | **`84.3 tok/s`** | 2/2 exact |
| **`256K`** | `260,190 tok` | **`6,237.6 tok/s`** | **`41.71 s`** | **`76.3 tok/s`** | **`86.2 tok/s`** | 2/2 exact |

*Note: Table above is end-to-end live HTTP (incl. tokenization, IPC, and first-token decode; with Thinking ON: `24K` `7,348.0 tok/s / 3.20 s`, `34K` `7,230.2 / 4.71 s`, `136K` `6,637.3 / 20.92 s`, `205K` `6,392.3 / 32.66 s`, `256K` `6,190.3 / 42.03 s`, 10/10 needles exact). Pure engine `--profile` (4K chunk) reaches **`8,254 tok/s @ 24K`**, **`8,021 tok/s @ 128K`**, and **`7,726 tok/s @ 256K`**.*

**(b) True 100% Overlapped `2 × 146K` (>128K) Concurrent Decode**

Both slots load distinct ~146K repository contexts first (cold prefill **`6,685.7 / 6,684.5 tok/s`**, **`21.85 s / 21.94 s`**, **`+8.3%`** vs `v0.3.0`), then launch `512`-token generation simultaneously:

| Workload | Slot 0 (`~146K` ctx) | Slot 1 (`~146K` ctx) | Aggregate Decode | Behavior |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K Pure Code** (No-Thinking) | **`71.5 tok/s`** | **`91.5 tok/s`** | **`162.9 tok/s`** (`~81.5`/slot) | High dual-slot throughput at 146K context |
| **2 × 146K Prose / Analysis** (No-Thinking) | **`39.7 tok/s`** | **`43.2 tok/s`** | **`82.9 tok/s`** (`~41.5`/slot) | QSA Top-512 sparse + $O(1)$ GDN state |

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

#### (b) Prefill Component & Whole-Engine Hardware Roofline & Utilization Rate (`--profile`, `8×262K`, 26L LoRA, `v0.4.0`)

Because Thor-U's NVFP4 ridge point is **`2,639 FLOPs/Byte`**, even at `T=4096` prefill simply streaming all 40 layers × 256 NVFP4 experts once from LPDDR5X costs **`18.29 GB / 266 GB/s = 68.7 ms`** (while pure NVFP4 Tensor Core compute takes only `14.7 ms`). Prefill remains predominantly **memory-bandwidth bound**:

| Prefill Component / Stage | Primary Bound | Measured (`--profile`) | Strict Physical Floor (`266 GB/s` / Dense TC) | **Roofline Utilization Rate** | Status & Remaining Zero-Loss Headroom |
| --- | --- | ---: | ---: | ---: | --- |
| **LM Head** (last token FP8) | Memory BW | **`1.98 ms`** | `1.91 ms` | **`96.5%`** | **At physical silicon wall** |
| **MoE40 (`T=2048`, Mode 9)** | Memory BW (`18.29 GB` W + `4.1 GB` act) | **`91.79 ms`** | `84.2 ms` (weights-only `68.7 ms`, compute `7.3 ms`) | **`91.7%`** | **Near physical wall** (`cuBLAS 13.11` Grouped + 8-stage `tcgen05`) |
| **MoE40 (`T=4096`, Mode 9)** | Memory BW (W + act + large-expert `gu_buf`) | **`149.09–150.28 ms`** | `99.7 ms` (zero-spill ideal) / `~114 ms` (chunked GEMM) | **`66.3%–66.9%`** (**`~76%`** practical) | Large experts (`c>80`) still spill `gu_buf`; native fused `tcgen05` SwiGLU could save `~25–35 ms` |
| **Dense FP8 Large GEMMs** (`qkv_4k` / `out_2k`) | Compute / Writeback Ridge | **`23.89 / 5.44 ms`** | `~15.7 / 3.9 ms` (compute only) | **`65.6%–72.0%`** (`~90%+` at ridge) | Boot-time FP8 + BF16 heuristic autotuning (`230–253 TFLOPS`) |
| **HC4 ×80 (`T=4096`, Single-Wave v3)** | Memory BW (`hyper [4K, 8192] BF16 = 67 MiB`) | **`123.79–124.05 ms`** | `55.0 ms` (1-pass ideal) / `95.4 ms` (2-pass model) | **`44.3%`** (2-pass **`76.9%`**) | 14-SM double-buffered TMEM + XOR SMEM + 256-bit `v8` saves `11.7 ms` (+`7 ms` deferred `row_scale`) |
| **GDN30 (`T=4096`, Single-Wave Chunk-64)** | L2 / Memory + Serial Recurrence | **`135.92–135.97 ms`** | `46.2 ms` (FP8 proj `23.5 ms` + WY stream `22.7 ms`) | **`34.0%`** (proj `~62%`) | Single-wave 14-SM 2.5-head `tcgen05` + `20 MiB < 24 MiB L2` + 4-CTA/SM solve cuts `24.2 ms`; cross-stage fusion has `~25–35 ms` left |
| **QSA10 (`T=4096`, `24K → 256K`)** | Union KV Read + Exact BF16 Indexer Sort | **`78.72 → 114.13 ms`** | `22.1 → 36.3 ms` (ideal Top-2048 + idx GEMM) | **`28.1% → 31.8%`** (**`~75%–82%`** union-adj.) | 10-warp 3-stage TMA + back-to-back `tcgen05` exact BF16 indexer (`-55.9 ms` @ 256K; zero-loss rule forbids lossy FP8 indexing) |
| **Full Engine `PREFILL_24K` (`T=2048`)** | Mixed | **`264.42 ms` (`7,745 tok/s`)** | `152.4 ms` (`13,438 tok/s`) · 2-pass `172.6 ms` | **`57.6%`** (2-pass **`65.3%`**) | **`-24.4 ms (+9.2%)`** vs `v0.3.0`; `MoE40` at `91.7%` |
| **Full Engine `PREFILL_4K_24K` (`T=4096`)** | Mixed | **`496.27 ms` (`8,254 tok/s`)** | `228.9 ms` (`17,894 tok/s`) · 2-pass `269.3 ms` | **`46.1%`** (2-pass **`54.3%`**) | **`-53.3 ms (+10.7%)`** vs `v0.3.0`; first past `8.2K tok/s` |
| **Full Engine `PREFILL_4K_128K` (`T=4096`)** | Mixed | **`510.65 ms` (`8,021 tok/s`)** | `235.3 ms` (`17,408 tok/s`) · 2-pass `275.7 ms` | **`46.1%`** (2-pass **`54.0%`**) | **`-67.9 ms (+13.3%)`** vs `v0.3.0`; `8K+` sustained at 128K |
| **Full Engine `PREFILL_4K_256K` (`T=4096`)** | Mixed | **`530.15 ms` (`7,726 tok/s`)** | `243.1 ms` (`16,849 tok/s`) · 2-pass `283.5 ms` | **`45.9%`** (2-pass **`53.5%`**) | **`-95.7 ms (+18.0%)`** vs `v0.3.0`; `7.7K+` at 256K exact BF16 |

#### (c) Summary of `v0.4.0` Zero-Loss Optimizations

1. **QSA10 10-Warp 3-Stage TMA + Back-to-Back `tcgen05` Exact BF16 Indexer (`-15.1 ms @ 24K` / `-55.9 ms @ 256K`)**: Transposed `M128×N256` indexer kernel with zero warp shuffles, FTZ-proof `u32` threshold comparison, tail-wave `Split-G`/`N160` load balancing, single-pass `keep_mask` exact tie-breaking compaction, and fused `o_proj` `d_part_amax`.
2. **GDN30 Single-Wave 14-SM 2.5-Head Persistent `tcgen05` Inter-Chunk + L2-Fit Working Set (`-24.2 ms @ 4K`)**: Exploiting Blackwell `sm_110a`'s hard 1-CTA/SM limit for `tcgen05.alloc`, collapses 32-CTA 3-wave scheduling (`14+14+4`) into a single `Grid=14` wave (`512/512` TMEM cols, `216 KiB` 1024B-aligned SMEM, 0 spills); removes `buf_Q_dec/buf_K_dec` and aliases `buf_U = buf_K_beta_g` to shrink working set from `34 → 20 MiB (< 24 MiB L2)`; fuses SMEM Tensor Core `kkqk_solve_fused` at 4 CTA/SM (eliminating 60 batched GEMMs).
3. **HC4×80 Single-Wave 14-SM Double-Buffered-TMEM + 256-bit `v8` Epilogue (`-11.7 ms` + `-7 ms` deferred `row_scale`)**: `k_hc4_up_mix_tcgen05_v3<FULL64>` splits 512 TMEM cols into two 256-col ping-pong buffers to overlap chunk `i+1` Tensor Core MMAs 100% with chunk `i` epilogue, drains via 0-bank-conflict XOR-swizzled `64 KiB` SMEM directly into 256-bit `ld/st_v8_u32` (`168` regs, 0 spills), paired with `cuBLASLt` BF16 autotuning and cross-bucket deferred `row_scale` fusion.
4. **MoE40 8-Stage Deep-Prefetch `tcgen05` + `cuBLAS 13.11` Mode 9 (`-2.3~-3.5 ms @ 4K`)**: Upgrades `tc05_gu_mp4` to 8-stage `164 KiB` SMEM deep prefetch and `tc05_dn_mp4` to 8-slot `176 KiB` upfront 2-group `cp.async` with 2 MMA barriers and 32-row TMEM epilogue (0 spills), tuned Mode 9 threshold (`th=80`), plus `cuBLASLt` BF16 `shared_gate_up` autotuning.
5. **Self-Contained Offline CUDA 13 Runtime + Native Prometheus `/metrics`**: Preserves embedded `$ORIGIN/../cuda13` `DT_RPATH` and Release `v0.4.0` air-gapped tarballs, plus zero-dependency `/metrics` (`pico_qwen4_*` + `vllm:*` compat).

### 5. Native Qwen4-VL Multimodal Vision (100% Lossless BF16 27L ViT)

Enabled by default directly from raw Safetensors (**27-layer BF16 ViT + 2×2 Spatial Merger**, **`851.8 MiB`** VRAM; pass `--no-vision` to disable), featuring 3D interleaved M-RoPE, OpenAI `image_url` (base64/data URI) and Anthropic `image` blocks, and **Q-tiled cuBLAS BF16 Tensor Core** vision attention (**`6.6×–7.1×`** faster on large images):

| Image (`8×262K` + DFlash2 + LoRA, No-Thinking `t=0`) | Total Prompt Tokens | End-to-End TTFT (incl. ViT) | Decode Speed | Quality Check |
| --- | ---: | ---: | ---: | --- |
| **`assets/banner.png`** (high-res banner) | `1,883 tok` | **`3.11 s`** | **`141.4 tok/s`** | Accurate OCR & layout |
| **`assets/benchmarks.png`** (high-res chart grid) | `3,721 tok` | **`12.96 s`** | **`154.9 tok/s`** | Accurate chart extraction |

### 6. Standard Quality Evals & Zero-Compromise Verification

| Evaluation / Check | Measured Result |
| --- | --- |
| **OpenAI HumanEval (164/164 unit tests)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`154 / 164 = 93.90% Pass@1`**, avg **`210.7 tok/s`** |
| **GSM8K (100 problems)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`98 / 100 = 98.0% Exact Match`**, avg **`164.7 tok/s`** |
| **QSA Sparse Indexer Top-512 Recall** (unconditional BF16, zero lossy approximations) | **`100.00%` (512/512)**; `tcgen05` Flash-Sparse-4 V4 accumulates in FP32 TMEM (`max_err = 0.00073`) |
| **`--test-kernels`** (63 `sm_110a` PTX / `tcgen05` / Mode 9 Grouped NVFP4 / 5 ViT self-tests) | **63/63 PASS** on both `cuBLAS 13.11` (Mode 9) and `CUDA 13.2` fallback (Mode 5): `moe_tcgen05_nvfp4 rel_l2=0, max_err=0` |
| **`--test-parity`** (greedy DFlash2 ON vs OFF) & **`--test-batch4`** (`blk=8`) | **100% bit-exact** (`4/4` concurrent slots bit-exact vs solo; GDN `M=4` vs `M=1` 0-ULP bit-exact) |
| **`--test-prefix-cache`** (cross-slot D2D clone & 3-tier eviction) | **PASS**, `max_logit_diff = 0.000000`, `cos = 1.00000000` |
| **20.9K Multi-Turn Prefix Cache TTFT** | Direct **`2.805 s → 0.080 s` (`35.2×`)** |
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

Release `v0.4.0` ships a self-contained user-mode runtime bundle (`pico-thor-cuda13-runtime-v0.4.0.tar.gz`, `~627 MiB`: CUDA 13.2 compat + `cuBLAS 13.11.0.59` + `libcudart.so.13` + verified prebuilt `v0.4.0` `sm_110a` binary) — **no OS flashing, no system driver changes, and neither `nvcc` nor `g++` is required**:

```bash
git clone https://github.com/tu95/pico-thor-qwen4.git
cd pico-thor-qwen4

# Download & verify self-contained CUDA 13 + cuBLAS 13.11 runtime + prebuilt binary
./scripts/setup_cuda13_thor.sh
# Optional: add --with-toolkit (extra 73 MiB offline nvcc 13.2) if you have g++ and want to build from source
# ./scripts/setup_cuda13_thor.sh --with-toolkit

pip install -r requirements.txt  # tiktoken (+ Pillow/numpy for multimodal images; zero PyTorch/transformers)
```

*(For air-gapped Thor benches, copy the Release `v0.4.0` tarballs + `SHA256SUMS.txt` and run `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/assets`; set `PICO_GH_MIRROR` if behind a mirror.)*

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
- **`cuBLAS 13.11` Hybrid Grouped NVFP4 MoE (Mode 9) + 8-Stage Deep-Prefetch `tcgen05` + Boot-Time Autotuner (`src/kernels/moe_nvfp4.cu`, `dense.cu`)**: Dynamically detects `cublasLtGetVersion() >= 130400` and selects **Mode 9** — combining 8-stage `164–176 KiB` SMEM native `sm_110a` grouped `tcgen05.mma.kind::mxf4nvf4.block_scale.block16` for small experts (overlapped with Shared Expert) with zero-sync chunked `cuBLAS 13.11` Grouped NVFP4 GEMM for large experts (`th=80`), falling back seamlessly to Mode 5 on CUDA 13.2, paired with boot-time FP8 & BF16 heuristic autotuning.
- **Native Multimodal Vision Encoder (`src/kernels/vision.{cuh,cu}`, `server.py`)**: 27-layer BF16 ViT + 2×2 Spatial Merger + 3D interleaved M-RoPE + Q-tiled cuBLAS BF16 Tensor Core vision attention (`6.6×–7.1×` faster on large images), supporting `VREQ` binary IPC and OpenAI/Anthropic image APIs.
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4 (`src/kernels/qsa.cu`)**: Full FP32 TMEM accumulation, direct zero-hash/zero-sort union builder, unconditional 100% bit-exact BF16 262K sparse indexing; long-context prefill uses a 10-warp 3-stage TMA + back-to-back `tcgen05` exact BF16 indexer (zero shuffle, FTZ-proof `u32` threshold, tail-wave `Split-G` balancing, single-pass `keep_mask` exact compaction, cutting `55.9 ms` at 256K), plus 256-bit `v8` MMA scorer and warp-uniform radix Top-512 selector for 260K decode.
- **Single-Wave 14-SM Double-Buffered TMEM HC4 & Fused Decode (`src/kernels/hc4.cu`, `ple.cu`, `dense.cu`)**: `k_hc4_up_mix_tcgen05_v3` splits 512 TMEM cols into two 256-col ping-pong buffers for 100% MMA/epilogue overlap with XOR-swizzled 256-bit `v8` writeback (0 spills), plus cross-bucket deferred `row_scale` fusion from GDN/QSA; `T=1..64` 1-CTA fused routing, `S1` Tensor Core MMA, `336-CTA` dynamic expert queue, single-wave HC4 (`48/66 regs`), 5→2 fused PLE, and 28-CTA parallel argmax.
- **2-Way PLE Userspace Cache + True Overlapped Layer-0 Prefetch (`src/safetensors.cpp`, `src/engine.cu`)**: Streams Layer-1 PLE n-gram rows via `O_DIRECT` + 4 KiB page coalescing at **0 VRAM**, overlapping NVMe I/O with Layer 0.
- **Exact-FP32 GDN (0-ULP `M=4` Deferred Writeback & Single-Wave 14-SM `tcgen05` Chunk-64) & Production Continuous-Batching Daemon (`src/kernels/gdn.cu`, `src/main.cu`, `server.py`, `metrics.py`)**: FP32 2-Row `v8.u32` GDN WY-8 + 0-ULP `M=4` deferred state writeback + single-wave 14-SM 2.5-head persistent `tcgen05` inter-chunk (`512/512` TMEM, `20 MiB` L2-fit working set) and 4-CTA/SM fused SMEM Tensor Core `kkqk_solve_fused`; unified `B=1..8` split static CUDA Graphs, batch-adaptive DFlash2 block length, GPU exact Radix Top-K & penalty sampling, cross-slot D2D prefix clone + 3-tier eviction protection, `BREQ`/`VREQ` binary IPC, zero-dependency Prometheus `/metrics`, 4 s SSE keepalives, and instant disconnect cancellation.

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
