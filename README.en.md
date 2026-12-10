![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="DEPLOY_AGENT.md">Agent Auto-Deploy Playbook</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.6.0">Release v0.6.0</a>
</p>

# pico-thor-qwen4

A from-scratch, zero-PyTorch, zero-`transformers`, pure CUDA C++ / PTX (`sm_110a`) inference engine and production HTTP server for **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` + Native Lossless BF16 27L Vision Encoder** on **NVIDIA DRIVE Thor** (Blackwell embedded SoC) — loading raw Hugging Face Safetensors directly with **100% bit-exact BF16 sparse indexing**, strict zero-precision-loss NVFP4 execution, up to **`8 × 262K`** static concurrent slots, and **`4 × 262K`** as the recommended production sweet spot.

**What's New in `Prefill Wave-6` (Full-Range `24K → 256K` Live HTTP Cold Prefill Past 8,000+ tok/s)**:
- **20K Chunking + 18 MiB Persisting L2 Pinning + Hardware-Level Kernel Fusion + Zero-Copy Workspace Pooling**: Strictly zero precision loss over NVFP4 (`63/63 --test-kernels`, `--test-parity`, `4/4 --test-batch4`, and `7/7 --test-prefix-cache max_logit_diff=0.00000` all passing in empty `env -i` + `CUDA_LAUNCH_BLOCKING=1`), pushing **end-to-end live HTTP cold prefill** (incl. tokenization, HTTP, IPC, and first-token decode; 10/10 exact needles) past **`8,000+ tok/s`** across EVERY context tier — **`8,883.8 tok/s @ 24K` (`2.65 s`)**, **`8,829.5 tok/s @ 34K` (`3.86 s`)**, **`8,454.5 tok/s @ 136K` (`16.43 s`)**, **`8,265.6 tok/s @ 205K` (`25.26 s`)**, and **`8,082.5 tok/s @ 256K` (`32.19 s`, `+27.0%` / `-8.68 s` vs `v0.5.0`'s `40.87 s`)**! Pure engine `--profile` (default 20K chunk) hits **`9,539 tok/s @ 24K`**, **`9,145 tok/s @ 128K`**, and **`8,713 tok/s @ 256K`** (standalone `real_260k` 260,280-tok cold prefill **`8,015.1 tok/s` / `32.47 s`** in `env -i`); `2×146K` cold load hits **`8,478 tok/s` (`17.23 s`)** with dual-slot Code **`181.5 agg`**, 8-agent Pi Coding hits **`329.0 agg` (`41.1 tok/s` median)**, with zero decode regression.
- **Zero-Python Single-Binary Pure C++20 HTTP/SSE Server + Pure-GPU Web UI & Built-in Benchmark**: Single-process `build/pico-qwen4 --serve-http` embeds full OpenAI (Chat / Completions / Responses) & Anthropic (Messages / `count_tokens`) APIs, SGLang ops endpoints (`/health_generate`, `/get_model_info`, `/tokenize`, `/flush_cache`), native C++20 Qwen4 BPE tokenizer (**`23×`** faster than Python `tiktoken`, 100% token-for-token exact), native C++ vision preprocessor (`cos=1.0000000` vs Pillow/numpy, **`2.2–3×`** faster), and zero-dependency Prometheus `/metrics` (`pico_qwen4_*` + `vllm:*` compat) — with zero `server.py` or Python runtime deps. Serves a built-in pure-GPU unified-memory dashboard (`/`), live request/tool inspector (`/api-monitor`), and browser-native Decode (`×1..×16`) / Prefill (`4K..256K`) Benchmark suite adapted from MIT projects [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) (see [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)).
- **Self-Contained Offline CUDA 13 + `cuBLAS 13.11` Runtime (GitHub Release `v0.6.0`)**: Even on a **brand-new stock CUDA 12.x DRIVE OS Thor car unit** (no CUDA 13, no `nvcc`, no `g++`, no Python deps), run `./scripts/setup_cuda13_thor.sh` to install user-mode CUDA 13.2 forward-compat + `cuBLAS 13.11.0.59` + the verified prebuilt `v0.6.0` single binary — zero OS/driver changes, zero compilation, zero `LD_LIBRARY_PATH` setup.

---

## One-Sentence Auto-Deploy (Paste to Your Coding Agent)

Paste this single sentence into **Claude Code / Codex / OpenClaw / Cursor** on any NVIDIA DRIVE Thor machine (including a fresh stock CUDA 12.x car unit) — your agent will fetch [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md), pull the self-contained CUDA 13 + `cuBLAS 13.11` runtime and prebuilt pure-C++ single binary from Release `v0.6.0` (zero compilation, zero Python), and automatically complete storage-quota protection, HugePages setup, weight download, lossless verification, `systemd` deployment, and built-in Web speed-dashboard verification:

```text
Read and strictly follow https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md to deploy and verify pico-thor-qwen4 on this NVIDIA DRIVE Thor machine: pull the self-contained CUDA 13 + cuBLAS 13.11 runtime and prebuilt pure-C++ single binary from GitHub Release v0.6.0 (no OS/driver changes or Python runtime deps needed), defaulting to the 4×262K sweet-spot tier (or 6×262K / 8×262K if I specify), verify the built-in live Web speed dashboard & benchmark UI (http://<thor-ip>:8000/) and /api-monitor, and report the API URL, Web UI URLs, and measured speeds back to me.
```

### Built-in Live Speed Dashboard & One-Click Benchmark UI (Zero Extra Processes)

Once running, open **`http://<thor-ip>:8000/`** directly in your browser (served in-process on the same port, English/Chinese toggle):
- **Live Speed & Pure-GPU Dashboard (`/`)**: Real-time **Decode & Prefill tok/s hero counters + 60s charts**, **GPU unified-memory breakdown** (Weights / KV Cache / Workspace / Free), SM clock / load / temperature, per-slot concurrency & prefix-cache hit rates, and live server logs.
- **One-Click Benchmark Runner (top-bar `Benchmark` button or hotkey `B`)**: Run **Decode Concurrency Sweeps** (`×1 / ×2 / ×4 / ×8` default, up to `×16`, with 16 distinct coding prompts to prevent cache cheating; reports aggregate/per-stream tok/s, TTFT, and DFlash2 AL) and **Cold Prefill Sweeps** (`4K..256K` + custom sizes with auto cache flush & exact `/tokenize` calibration), with one-click copy & local run history.
- **Live Request & Tool-Call Inspector (`/api-monitor`)**: Inspect live prompts, reasoning traces, completions, tool calls, and per-request latency.

---

## Benchmarks on NVIDIA DRIVE Thor (Prefill Wave-6 · 20K Chunking + Persisting L2 + Fusion · 100% Lossless Defaults)

![pico-thor-qwen4 benchmark overview](assets/benchmarks-en.png)

> **Why `4×262K` is the Recommended Production Sweet Spot**: All tables below are measured on the fully loaded **`8×262K` + FP8 DFlash2 + 26L LoRA + 27L BF16 Vision** live deployment. At **4-way concurrency**, aggregate throughput already reaches **`278.7–285.5 tok/s`** while keeping per-user speed crisp at **`69.6–71.5 tok/s`** with `~5.6 GiB` (42.5G tier) or `11.11 GiB` (48G tier) GPU headroom. Scaling further to 8-way lifts aggregate throughput to `288–329 tok/s` with `34.5–41.1 tok/s` per-slot median.

### 1. Single-Stream & 4-Way Concurrent Decode (All Sampling Modes, Default FP8 DFlash2 + LoRA + Vision)

| Workload | Output | No-Thinking (`t=0`) | Thinking ON (`t=0`) | Production Stochastic (`temp=1.0, top_k=20, top_p=0.95`) | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| **Solo Code (`code_1x`)** | 320 tok | **`165.0 tok/s`** | **`157.3 tok/s`** | **`141.0 tok/s`** | PASS |
| **Solo Prose (`prose_1x`)** | 320 tok | **`74.0 tok/s`** | **`90.6 tok/s`** | **`74.9 tok/s`** | PASS |
| **Solo JSON (`struct_1x`)** | 320 tok | **`200.4 tok/s`** | **`177.3 tok/s`** | **`210.8 tok/s`** | PASS |
| **4-Way Code (`code_4x`)** | 4×512 / 4×256 | **`222.9 dec`** (`211.4 wall`) | **`199.2 dec`** (`186.6 wall`) | **`222.5 dec`** (`206.2 wall`) | 4/4 PASS |
| **4-Way Prose (`prose_4x`)** | 4×320 tok | **`180.0 dec`** (`167.0 wall`, `44.6`/slot) | — | — | 4/4 PASS |
| **4-Way JSON (`struct_4x`)** | 4×256 tok | **`338.8 dec`** (`308.9 wall`) | **`273.5 dec`** (`258.0 wall`) | **`322.0 dec`** (`298.1 wall`) | 4/4 PASS |

### 2. High-Concurrency Code & Realistic Pi Coding Agent (Isolated `8×262K`)

**(a) Pure Code Concurrency (`512` output tokens/slot, `temp=0.0`)**

| Concurrency | Mode | Aggregate Decode (`tok/s`) | End-to-End Wall (`tok/s`) | Per-Slot Median (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2-way** | No-Thinking | **`225.7`** | `207.0` | **`112.8`** | `0.17 s` |
| **4-way (Sweet Spot)** | No-Thinking | **`278.7`** | `254.5` | **`69.6`** | `0.27 s` |
| **6-way** | No-Thinking | **`265.3`** | `240.6` | **`44.2`** | `0.40 s` |
| **8-way** | No-Thinking | **`287.7`** | `257.3` | **`34.5`** | `0.49 s` |
| **4 / 6 / 8-way** | Thinking ON | **`225.6 / 226.0 / 248.2`** | `209.7 / 214.0 / 234.2` | **`56.4 / 37.3 / 30.7`** | `0.27–0.45 s` |
| **8-way JSON** | No-Thinking (`256 tok`) | **`438.6`** | `397.8` | **`55.1`** | `0.34 s` |

**(b) Realistic Multi-Turn Pi Coding Agent (`~26K` repo context + 6 tool schemas per agent)**

Turn 1 validates 100% tool calling (`4/4`, `6/6`, `8/8`); Turn 2 hits **`99.76%–99.77%`** GPU prefix cache and streams `512` tokens of complete C++20 patches & unit tests:

| Concurrent Agents | Sampling Mode | Prefix Cache Hit | TTFT p50 | Aggregate Decode (`tok/s`) | Per-Agent Median (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agents (Sweet Spot)** | Greedy / No-Thinking | `99.76%` | **`0.31 s`** | **`285.5`** | **`71.5`** |
| **6 Agents** | Greedy / No-Thinking | `99.76%` | **`0.42 s`** | **`289.9`** | **`48.4`** |
| **8 Agents** | Greedy / No-Thinking | `99.76%` | **`0.51 s`** | **`329.0`** | **`41.1`** |
| **8 Agents (Prod)** | `temp=0.6` / Thinking ON | `99.77%` | **`0.53 s`** | **`218.9`** | **`27.6`** |

### 3. Full-Range Cold Prefill (`24K → 256K`) & `2 × 146K` Concurrent Decode

**(a) Single-Stream Cold Prefill + Long-Context Decode (100% Exact BF16 Indexer, `cached=0`)**

| Context Tier | Prompt Tokens | Cold Prefill (`tok/s`) | Cold TTFT | No-Thinking Decode | Thinking Decode | Needle Check (Off/On) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`24K`** | `23,524 tok` | **`7,924.1 tok/s`** (Think **`8,883.8`**) | **`2.97 s`** (Think **`2.65 s`**) | **`86.1 tok/s`** | **`103.3 tok/s`** | 2/2 exact |
| **`34K`** | `34,038 tok` | **`8,829.5 tok/s`** | **`3.86 s`** | **`76.0 tok/s`** | **`79.4 tok/s`** | 2/2 exact |
| **`136K`** | `138,866 tok` | **`8,454.5 tok/s`** | **`16.43 s`** | **`80.6 tok/s`** | **`80.2 tok/s`** | 2/2 exact |
| **`205K`** | `208,798 tok` | **`8,265.6 tok/s`** | **`25.26 s`** | **`85.1 tok/s`** | **`80.9 tok/s`** | 2/2 exact |
| **`256K`** | `260,190 tok` | **`8,082.5 tok/s`** | **`32.19 s`** | **`88.6 tok/s`** | **`75.8 tok/s`** | 2/2 exact |

*Note: Table above is end-to-end live HTTP (incl. tokenization, IPC, and first-token decode; with Thinking ON: `24K` `8,883.8 tok/s / 2.65 s`, `34K` `8,714.5 / 3.90 s`, `136K` `8,370.3 / 16.59 s`, `205K` `8,136.0 / 25.66 s`, `256K` `7,980.6 / 32.60 s`, 10/10 needles exact). Standalone engine 260,280-tok cold prefill (`env -i`) reaches **`8,015.1 tok/s` (`32.47 s`)**; `--profile` (default 20K chunk) reaches **`9,539 tok/s @ 24K`**, **`9,145 tok/s @ 128K`**, and **`8,713 tok/s @ 256K`** (`8,950 / 8,566 / 8,116 tok/s` at 4K chunk).*

**(b) True 100% Overlapped `2 × 146K` (>128K) Concurrent Decode**

Both slots load distinct ~146K repository contexts first (cold prefill **`8,478.2 / 8,465.9 tok/s`**, **`17.23 s / 17.32 s`**, **`+23.8%`** vs `v0.5.0`), then launch `512`-token generation simultaneously:

| Workload | Slot 0 (`~146K` ctx) | Slot 1 (`~146K` ctx) | Aggregate Decode | Behavior |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K Pure Code** (No-Thinking) | **`79.7 tok/s`** | **`101.8 tok/s`** | **`181.5 tok/s`** (`~90.8`/slot) | High dual-slot throughput at 146K context |
| **2 × 146K Prose / Analysis** (No-Thinking) | **`35.5 tok/s`** | **`49.8 tok/s`** | **`85.3 tok/s`** (`~42.7`/slot) | Reuses `124.9K` Anchor (85.5% hit); QSA Top-512 sparse + $O(1)$ GDN state |

### 4. Hardware Roofline Ceilings & Utilization Rates (Decode + Prefill · Strict Zero Precision Loss)

> **Roofline Utilization Rate Definition**: `Utilization Rate = Physical Hardware Floor Time / Measured Engine Time × 100%` (closer to `100%` means closer to the physical silicon ceiling). All bounds are computed from the exact **NVIDIA DRIVE Thor-U (`p3960-0010`, `14 SMs @ 1.530 GHz`, `24 MiB L2`, `256-bit LPDDR5X-8533`)** silicon limits:
> - **Memory Bandwidth Ceiling**: **`273.1 GB/s`** theoretical pin limit · **`266.0 GB/s`** measured streaming read peak (`265.7–268.4 GB/s`) · **`0.35 ms`** empty floor for `591` CUDA Graph node transitions.
> - **Blackwell `sm_110a` 5th-Gen Tensor Core Dense Peaks** (`14 SMs × 1.530 GHz`): **BF16 `175.5 TFLOPS`** (ridge `660 FLOPs/Byte`) · **FP8 `351.0 TFLOPS`** (ridge `1,319 FLOPs/Byte`) · **NVFP4 `701.9 TFLOPS`** (ridge **`2,639 FLOPs/Byte`**; 2:4 sparse `1,403.8 TFLOPS`).

#### (a) Pure Decode Hardware Memory-Bandwidth Roofline & Utilization Rate (`--no-dflash`, 26L LoRA, `pos=2K`)

With **native 256-bit `ld/st.global.v8.u32`, 0-ULP deferred GDN `M=4` state writeback, single-wave HC4 (`48/66 regs`), MoE S1 Tensor Core MMA + 336-CTA dynamic queue, 5→2 fused PLE, and 28-CTA parallel argmax**, pure target decode hits the physical LPDDR5X wall across all batch sizes with **zero precision loss**:

| Workload (CUDA Graph / Eager) | Mandatory Traffic / Step (`gdn_M=4`) | Physical Transfer Floor (`266 GB/s` / incl. Graph) | Measured Time & Speed | Effective BW | **Roofline Utilization Rate** (vs Measured BW / `273.1 GB/s` Pin) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **LM Head Standalone (FP8 `248K×2K`)** | `0.509 GB` | `1.91 ms` (pin `1.86 ms`) | **`1.94 ms`** | **`262.4 GB/s`** | **`98.5%`** (pin `95.9%`) | **At physical silicon wall** |
| **`B=1` Solo (CUDA Graph)** | `~3.01 GB` | `11.32 ms` (`+0.35ms` Graph = **`11.67 ms`**) | **`12.88 ms`** (`77.6 tok/s`, Ph0 `12.68 ms`) | **`233.7 GB/s`** (Ph0 `237.4`) | **`90.6%`** (Ph0 **`92.0%`** · pin `85.6% / 86.9%`) | **Near physical ceiling** |
| **Speculative Verify `VERIFY_T8` (`1×8`)** | `~5.46 GB` | `20.53 ms` (pin `19.99 ms`) | **`21.94 ms`** (`365 tok/s`) | **`248.9 GB/s`** | **`93.6%`** (pin `91.1%`) | **At physical silicon wall** |
| **`B=4` Concurrent (CUDA Graph)** | `~4.70 GB` (~28 active experts) | `17.67 ms` (`+0.35ms` Graph = **`18.02 ms`**) | **`18.08 ms`** (`221.2 agg`, `55.3`/slot) | **`260.0 GB/s`** | **`97.7%`** (incl. Graph **`99.7%`** · pin `95.2%`) | **At physical silicon wall** |
| **`B=8` Concurrent (CUDA Graph)** | `~6.25 GB` (~44 active experts, w/ L2 reuse) | `~22.0–22.8 ms` (incl. Graph floor) | **`23.29 ms`** (`343.5 agg`, `42.9`/slot) | **`~260+ GB/s`** | **`~95%–98%`** | **At physical silicon wall**; higher solo speed via DFlash2 |

#### (b) Prefill Component & Whole-Engine Hardware Roofline & Utilization Rate (`--profile`, `8×262K`, 26L LoRA, Prefill Wave-6)

Because Thor-U's NVFP4 ridge point is **`2,639 FLOPs/Byte`**, streaming all 40 layers × 256 NVFP4 experts once costs **`18.29 GB / 266 GB/s = 68.7 ms`**. Wave-6 raises the default chunk size to **`20,480` tokens** (amortizing expert weights `5×`), paired with 18 MiB persisting L2 pinning, L2-hot per-token FP8 GDN output, MoE-HC4 fusion, 10-CTA/SM hardware `ATOMS.ADD` compaction, and `W=128` local complementary ordering — pushing pure engine prefill to **`8,713–9,539 tok/s`**:

| Prefill Component / Stage | Primary Bound | Measured (`--profile`) | Strict Physical Floor (`266 GB/s` / Dense TC) | **Roofline Utilization Rate** | Status & Optimization Progress |
| --- | --- | ---: | ---: | ---: | --- |
| **LM Head** (last token FP8) | Memory BW | **`1.98 ms`** | `1.91 ms` | **`96.5%`** | **At physical silicon wall** |
| **PLE** (Layer-1 dilated conv + gate) | Memory BW | **`3.52 ms`** (20K `17.72 ms`) | `~2.15 ms` (4K) | **`61.1%`** | Zero `scratch_gated` traffic + 2D-parallel `v8` + 32-thread Chunk-0 `O_DIRECT` |
| **MoE40 (`T=4096`, Mode 9)** | Memory BW (W + act) | **`136.20–136.69 ms`** | `99.7 ms` (zero-spill ideal) / `~114 ms` (chunked) | **`73.1%`** (**`~83.6%`** practical) | **`-10.8 ms`** vs `v0.5.0` (`th=96`, `K_lg=16` 1-stream, `ca` L2 gather, HC4 fusion) |
| **MoE40 (`T=20480`, Mode 9)** | Compute + Activation BW | **`468.71–468.81 ms`** (`22.9 ms/1K`) | `~322 ms` (`68.7 ms` W amortized 5× + act) | **`68.7%`** | **`-31.3%`** per-token cost vs 4K; `18.29 GB` weight streaming fully amortized |
| **HC4 ×80 (`T=4096 / 20480`)** | Memory BW + Fused MoE/Pre-Amax | **`127.15 ms`** / **`605.91 ms`** (`121.2 ms/4K`) | `95.4 ms/4K` (2-pass model) | **`75.0%–78.7%`** | 18 MiB persisting L2 pin + 0-spill `NT=2` (64 regs) + fused `silu_quant_down` & `up_prefold` |
| **GDN30 (`T=4096 / 20480`)** | L2 / Memory + Serial Recurrence | **`124.48 ms`** / **`605.60 ms`** (`121.1 ms/4K`) | `46.2 ms/4K` (FP8 proj + WY stream) | **`37.1%–38.2%`** | `macro_chunks=7` (16.6 MiB L2-fit) + single-round FP32 `solve_wu=2` + L2-hot FP8 `out_v` + `prep_v7` |
| **QSA10 (`T=4096`, `24K → 256K`)** | Union KV Read + Exact BF16 Indexer | **`63.38 → 110.55 ms`** | `22.1 → 36.3 ms` | **`32.8%–34.9%`** | Merged `K/V/IQK` 1× BF16 GEMM + 960t `filter_v4` + 10-CTA `compact_run_v4` + `W=128` zip |
| **QSA10 (`T=20480`, `24K → 128K → 256K`)** | Union KV Read + Exact BF16 Indexer | **`443.90 → 537.04 → 648.01 ms`** | `110.5 → 181.5 ms` (ideal Top-2048) | **`~80%+`** (union-adj.) | `16384` grp/shot + `cg` streaming KV + 8W Flash; breaks `8K` live HTTP at 256K |
| **Full Engine `PREFILL_4K_24K` (`T=4096`)** | Mixed | **`457.67 ms` (`8,950 tok/s`)** | `228.9 ms` · 2-pass `269.3 ms` | **`50.0%`** (2-pass **`58.8%`**) | **`-18.9 ms`** vs `v0.5.0`, **`+20.0%`** vs `v0.3.0` |
| **Full Engine `PREFILL_4K_128K` (`T=4096`)** | Mixed | **`478.16 ms` (`8,566 tok/s`)** | `235.3 ms` · 2-pass `275.7 ms` | **`49.2%`** (2-pass **`57.7%`**) | **`-14.1 ms`** vs `v0.5.0`, **`+21.0%`** vs `v0.3.0` |
| **Full Engine `PREFILL_4K_256K` (`T=4096`)** | Mixed | **`504.65 ms` (`8,116 tok/s`)** | `243.1 ms` · 2-pass `283.5 ms` | **`48.2%`** (2-pass **`56.2%`**) | **`-7.3 ms`** vs `v0.5.0`, **`+24.0%`** vs `v0.3.0` |
| **Full Engine `PREFILL_20K_24K` (`T=20480`)** | Mixed (Wave-6 default) | **`2,146.88 ms` (`9,539 tok/s`)** | — | — | **24K past `9.5K tok/s`** (`+11.0%` vs `v0.5.0`'s `8,595`) |
| **Full Engine `PREFILL_20K_128K` (`T=20480`)** | Mixed (Wave-6 default) | **`2,239.57 ms` (`9,145 tok/s`)** | — | — | **128K past `9.1K tok/s`** (`+9.9%` vs `v0.5.0`'s `8,321`) |
| **Full Engine `PREFILL_20K_256K` (`T=20480`)** | Mixed (Wave-6 default) | **`2,350.47 ms` (`8,713 tok/s`)** | — | — | **Full-256K past `8.7K tok/s`** (standalone `260K` cold **`8,015.1 tok/s`**) |

#### (c) Summary of Prefill Wave-6 Zero-Loss Optimizations

1. **`20,480`-Token Chunking + Zero-Copy Workspace Pooling (`~6.8 GiB` VRAM saved, `+27.0%` 256K HTTP cold prefill)**: Raises default prefill chunking to `20,480` tokens (`5×` fewer reads of the `18.29 GB` MoE weights), while pooling mutually-exclusive HC4/GDN/QSA buffers into a single `520 MiB` `ws_stage_pool_`, aliasing PLE into `960 MiB` `ws_shared_big_`, sizing DFlash2 `ws_aux_concat_` strictly to the trailing `kDfWindow = 2048` rows (`400 → 40 MiB`), and reusing `ws_shared_big_` for boot-time `cuBLASLt` autotuning (zero extra VRAM spike; full `8×262K` + 27L ViT boots cleanly with `0.59 GiB` GPU free, `4×262K` leaves `11.11 GiB` free).
2. **GDN30 L2-Resident Pipeline & Single-Round FP32 Fusion (`-8.3 ms @ 4K`, `121.1 ms/4K @ 20K`)**: `macro_chunks=7` keeps the working set at `16.6 MiB < 24 MiB L2`; adds 256-thread reg-prefolded `k_gdn_conv_prep_fused_v7` (5 CTAs/SM), single-round FP32 `solve_wu=2` dual-packing, shared-`sm_T` `WU_V2`, fused `alpha/beta`, and L2-hot per-token FP8 `out_v` quantization feeding `294 TF` `out_proj` with deferred `tok_scale` into HC4.
3. **HC4 ×80 Persisting L2 Pin + Fused MoE/SiLU/Pre-Amax + 0-Spill `NT=2`**: Pins `scratch_xn` in Thor's 18 MiB persisting L2 partition; enables `PICO_MOE_PREFILL_FUSE_HC4` by default, fuses `silu_quant_down` into `up_mix_v4`, pre-folds `w_up_row_scale*0.5` into TMEM drain, and dispatches 64-reg 0-spill `NT=2` on non-MoE paths.
4. **QSA10 10-CTA/SM Hardware Atomic Compaction + `W=128` Local Zip + Merged `K/V/IQK`**: Merges `K/V/IQK` into one `[1664, 2048]` BF16 GEMM (3× fewer `x_in` reads, zero extra quant); adds 960-thread `filter_v4` (`TILE_T=3136`), 10-CTA/SM `ATOMS.ADD` + 2K reg-cache `compact_run_v4` (`16384 grp/shot`), `W=128` local complementary block ordering, and `cg` streaming 8W Flash.
5. **MoE40 Mode 9 20K Tuning + 32-Thread Chunk-0 PLE + Branched Anchor Guard**: Tunes Mode 9 defaults (`th=96`, `K_lg=16` single-stream, `ca` L2 gather), upgrades Chunk-0 `O_DIRECT` PLE to 32 threads, and guards `is_stride` against overwriting usable `8×262K` DFlash2 Anchors (`rem >= kDfWindow`), lifting `2×146K` branched cache hit from `0% → 85.5%`.

### 5. Native Qwen4-VL Multimodal Vision (100% Lossless BF16 27L ViT)

Enabled by default directly from raw Safetensors (**27-layer BF16 ViT + 2×2 Spatial Merger**, **`851.8 MiB`** VRAM; pass `--no-vision` to disable), featuring 3D interleaved M-RoPE, OpenAI `image_url` (base64/data URI) and Anthropic `image` blocks, and **Q-tiled cuBLAS BF16 Tensor Core** vision attention (**`6.6×–7.1×`** faster on large images):

| Image (`8×262K` + DFlash2 + LoRA, No-Thinking `t=0`) | Total Prompt Tokens | End-to-End TTFT (incl. ViT) | Decode Speed | Quality Check |
| --- | ---: | ---: | ---: | --- |
| **`assets/banner.png`** (high-res banner) | `1,883 tok` | **`3.04 s`** | **`105.2 tok/s`** | Accurate OCR & layout |
| **`assets/benchmarks.png`** (high-res chart grid) | `3,721 tok` | **`12.96 s`** | **`144.8 tok/s`** | Accurate chart extraction |

### 6. Standard Quality Evals & Zero-Compromise Verification

| Evaluation / Check | Measured Result |
| --- | --- |
| **OpenAI HumanEval (164/164 unit tests)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`154 / 164 = 93.90% Pass@1`**, avg **`216.4 tok/s`** |
| **GSM8K (100 problems)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`97 / 100 = 97.0% Exact Match`**, avg **`170.2 tok/s`** |
| **QSA Sparse Indexer Top-512 Recall** (unconditional BF16, zero lossy approximations) | **`100.00%` (512/512)**; `tcgen05` Flash-Sparse-4 V4 accumulates in FP32 TMEM (`max_err = 0.00073`) |
| **`--test-kernels`** (63 `sm_110a` PTX / `tcgen05` / Mode 9 Grouped NVFP4 / 5 ViT self-tests) | **63/63 PASS** in empty `env -i` + `CUDA_LAUNCH_BLOCKING=1`: `moe_tcgen05_nvfp4 rel_l2=0, max_err=0`, `qsa_indexer_tiled` 100% bit-exact |
| **`--test-parity`** (greedy DFlash2 ON vs OFF) & **`--test-batch4`** (`blk=8`) | **100% bit-exact** (solo & `4/4` concurrent slots bit-exact; GDN `M=4` vs `M=1` 0-ULP bit-exact) |
| **`--test-prefix-cache`** (7 checks: 20K chunking, cross-slot D2D clone & 3-tier eviction) | **7/7 PASS** (DFlash2 ON & OFF, incl. `22,528`/`26,624` resume & `20,479`/`1,535` odd-boundary audit), `max_logit_diff = 0.000000`, `cos = 1.00000000` |
| **20.9K Multi-Turn Prefix Cache TTFT** | Direct **`2.441 s → 0.097 s` (`25.3×`)** (cold 20.9K sped up to `8,549 tok/s`) |
| **Live Multi-Hour Claude Code Workload** (`112K–173K` context, 300+ turns) | **`96.8%–99.2%`** cache hit · `pf_p50 = 356–574 ms` · `/health 8 ms` · `0` nvmap/OOM errors |

---

## Thor HugePages Sizing Guide (Required on DRIVE OS)

On DRIVE OS RT kernels (`58.68 GiB` usable unified RAM, `2 MiB` HugePages), `nvmap_page_pool` does not shrink back to host RAM. **Always reserve `vm.nr_hugepages` before running long contexts**:

| Tier | Concurrency × Context | Recommended `vm.nr_hugepages` | GPU Carveout (`2 MiB/page`) | Engine GPU Usage (Weights+FP8 DFlash2+KV+20K Pool) | GPU Free | Recommended `PICO_PLE_CACHE_MB` | Host `MemAvailable` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Lightweight** | `1 × 262,144` | **`16384`** | `32.00 GiB` | `~27.48 GiB` (incl. ViT, `2 Tip + 4 Anchor`) | `~4.5 GiB` | `2048` (default) | `~22 GiB` |
| **Recommended Sweet Spot** | **`4 × 262,144`** (`1.05M` pos) | **`21760`** | **`42.50 GiB`** | **`~36.89 GiB`** (incl. ViT, `2 Tip + 4 Anchor`) | **`~5.6 GiB`** (`11.11 GiB` @ 48G) | `2048` (default) | **`~11.5 GiB`** |
| **Max Concurrency** | **`8 × 262,144`** (`2.10M` pos) | **`24576`** | **`48.00 GiB`** | **`~47.41 GiB`** (incl. 852 MiB ViT, `1 Tip + 1 Anchor`) | **`0.59 GiB`** (`~1.44 GiB` `--no-vision`) | **`1024`** (recommended) | **`~3.0 GiB`** |

```bash
# Reserve HugePages (21760 for 4x262K; 24576 for 8x262K)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
cat /proc/sys/vm/nr_hugepages && free -h
```

---

## Manual Deployment Guide (NVIDIA DRIVE Thor · Stock CUDA 12.x Ready)

> Full autonomous instructions also live in [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md).

### 1. Pull Self-Contained CUDA 13 + `cuBLAS 13.11` Runtime & Prebuilt Single Binary

Release `v0.6.0` ships a self-contained user-mode runtime bundle (`pico-thor-cuda13-runtime-v0.6.0.tar.gz`: CUDA 13.2 compat + `cuBLAS 13.11.0.59` + `libcudart.so.13` + verified prebuilt `v0.6.0` Wave-6 pure-C++ single binary) — **zero OS flashing, zero compiler (`nvcc`/`g++`), and zero Python runtime dependencies**:

```bash
git clone https://github.com/tu95/pico-thor-qwen4.git
cd pico-thor-qwen4

# Download & verify self-contained CUDA 13 + cuBLAS 13.11 runtime + prebuilt v0.6.0 binary
./scripts/setup_cuda13_thor.sh
# Optional: add --with-toolkit (extra 72 MiB offline nvcc 13.2) if you have g++ and want to rebuild from source
# ./scripts/setup_cuda13_thor.sh --with-toolkit && make -j$(nproc)
```

*(For air-gapped Thor benches, copy the Release `v0.6.0` tarballs + `SHA256SUMS.txt` and run `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/assets`; set `PICO_GH_MIRROR` if behind a mirror.)*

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
# 63 kernel tests (incl. Mode 9 Grouped NVFP4 & 5 ViT tests) + 100% bit-exact greedy parity
./build/pico-qwen4 --test-kernels
./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 --test-parity --max-tokens 128

# Reserve HugePages (and mask embedded partition-quota auto-cleaners) & install production systemd service (default 4x262K)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh
```

*(For `8×262K`, pass `PICO_MAX_SLOTS=8 PICO_HUGEPAGES=24576 PICO_PLE_CACHE_MB=1024`; optional overrides: `PICO_API_KEY`, `PICO_EXTRA_PATH`, `PICO_EXTRA_LD_LIBRARY_PATH`.)*

### 4. Built-in Web UI & API Usage (OpenAI & Claude Code Native)

Once started, open the built-in zero-build Web UI directly in your browser:
- **Pure-GPU Live Dashboard & Built-in Benchmark (`×1..×16` Decode / `4K..256K` Cold Prefill)**: `http://<thor-ip>:8000/`
- **Live Request / Tool-Call Inspector**: `http://<thor-ip>:8000/api-monitor`

```bash
# Health check & Prometheus metrics (native pico_qwen4_* + vllm:* compatible by default)
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics

# OpenAI /v1/chat/completions (/v1/completions, /v1/responses, and /v1/responses/input_tokens also supported)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a C++17 LRU cache."}],"max_tokens":512,"stream":true}'

# Native Claude Code (Anthropic /v1/messages + /v1/messages/count_tokens)
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="local-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude

# Full 11-test API / Vision / Metrics / Web UI regression suite
python3 tests/test_sglang_api.py http://127.0.0.1:8000

# Reproduce standardized HTTP benchmark
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
```

---

## Architecture & Engineering Design

- **Hardware & Defaults**: NVIDIA DRIVE Thor (Blackwell `sm_110a`, 14 SMs @ 1.53 GHz, 24 MiB L2, 228 KiB SMEM/SM, 512 TMEM cols, **`265.7–268.4 GB/s`** measured streaming LPDDR5X read peak), `--dense-dtype fp8 --kv-dtype fp8`, default **FP8 DFlash2 + shared FP8 `lm_head`** + **Lossless BF16 27L ViT** (`--no-vision` to disable).
- **`cuBLAS 13.11` Hybrid Grouped NVFP4 MoE (Mode 9) + 2D TMA `tcgen05` + Boot-Time Autotuner (`src/kernels/moe_nvfp4.cu`, `dense.cu`)**: Dynamically detects `cublasLtGetVersion() >= 130400` and selects **Mode 9** — combining 2D TMA 8-stage `164–177 KiB` SMEM native `sm_110a` grouped `tcgen05.mma.kind::mxf4nvf4.block_scale.block16` for small experts (overlapped with Shared Expert) with L2-hot chunk gather + zero-sync chunked `cuBLAS 13.11` Grouped NVFP4 GEMM for large experts (`th=160`) and `combine_v8`, falling back seamlessly to Mode 5 on CUDA 13.2, paired with boot-time FP8 & BF16 heuristic autotuning.
- **Native Multimodal Vision Encoder (`src/kernels/vision.{cuh,cu}`, `src/http/vision_prep.{hpp,cpp}`)**: 27-layer BF16 ViT + 2×2 Spatial Merger + 3D interleaved M-RoPE + Q-tiled cuBLAS BF16 Tensor Core vision attention (`6.6×–7.1×` faster on large images), with pure-C++ image decoding / EXIF orientation / Keys bicubic resize / BF16 packing (zero Pillow or numpy) for OpenAI `image_url` and Anthropic `image` blocks.
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4 (`src/kernels/qsa.cu`)**: Full FP32 TMEM accumulation, direct zero-hash/zero-sort union builder, unconditional 100% bit-exact BF16 262K sparse indexing; prefill combines zero-SMEM 256-bit `v8` prep with a 10-warp 3-stage TMA + back-to-back `tcgen05` exact BF16 indexer (exact-512 first-pass seed + 0-rewrite `min_key` Fast Path 3 + 10-CTA/SM hardware `ATOMS.ADD` exact compaction), plus 256-bit `v8` MMA scorer and warp-uniform radix Top-512 selector for 260K decode.
- **Single-Wave 14-SM Double-Buffered TMEM HC4 + 2D-Parallel `v8` PLE & Fused Decode (`src/kernels/hc4.cu`, `ple.cu`, `dense.cu`)**: `k_hc4_up_mix_tcgen05_v3` splits 512 TMEM cols into two 256-col ping-pong buffers for 100% MMA/epilogue overlap with XOR-swizzled 256-bit `v8` writeback (0 spills); PLE eliminates `128 MiB` `scratch_gated` round-trips and replaces the 4,096-step serial loop with a 2D-parallel `v8` dilated conv; all Dense FP8 helper kernels run at 256-bit `v8` width; `T=1..64` 1-CTA fused routing, `S1` Tensor Core MMA, `336-CTA` dynamic expert queue, single-wave HC4 (`48/66 regs`), 5→2 fused PLE, and 28-CTA parallel argmax.
- **2-Way PLE Userspace Cache + True Overlapped Layer-0 Prefetch (`src/safetensors.cpp`, `src/engine.cu`)**: Streams Layer-1 PLE n-gram rows via `O_DIRECT` + 4 KiB page coalescing at **0 VRAM**, overlapping NVMe I/O with Layer 0.
- **Exact-FP32 GDN & Pure C++20 Single-Process Continuous-Batching Server (`src/kernels/gdn.cu`, `src/main.cu`, `src/http/*`, `web/*`)**: FP32 2-Row `v8.u32` GDN WY-8 + 0-ULP `M=4` deferred state writeback + L2-resident `macro_chunks=7` persistent Chunk-64 prefill; unified `B=1..8` split static CUDA Graphs, batch-adaptive DFlash2 block length, GPU exact Radix Top-K & penalty sampling, cross-slot D2D prefix clone + 3-tier eviction protection; in-process zero-IPC C++20 HTTP/SSE server, zero-dependency Prometheus `/metrics`, pure-GPU Web dashboard, and built-in Decode/Prefill Benchmark runner.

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
- The built-in Web dashboard and benchmark runner are adapted from MIT-licensed [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and inspired by [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash); the native C++ HTTP server embeds [`cpp-httplib`](https://github.com/yhirose/cpp-httplib), [`nlohmann/json`](https://github.com/nlohmann/json), and [`stb_image`](https://github.com/nothings/stb) (full license texts in [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)).

---

## License

[MIT](LICENSE)
