![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.2.1">Release v0.2.1</a>
</p>

# pico-thor-qwen4

A from-scratch, zero-PyTorch, zero-`transformers`, pure CUDA C++ / PTX (`sm_110a`) inference engine and production HTTP server for **`Qwen4-35B-A3B-NVFP4` + `DFlash2`** on **NVIDIA DRIVE Thor** (Blackwell embedded SoC), loading raw Hugging Face Safetensors directly with zero disk weight conversion.

### What's New in `v0.2.1` (Zero-Compromise Lossless Defaults)

- **5,000+ tok/s Long-Context Prefill with Unconditional 100.00% Bit-Exact BF16 Indexing**: Powered by Blackwell `sm_110a` 5th-gen **`tcgen05` UMMA + TMEM Flash-Sparse-4 V4** (full FP32 TMEM accumulator, `max_err = 0.00073`), direct zero-hash/zero-sort union construction (`9.6×` faster), a 4-stream L2-resident `tcgen05` NVFP4 MoE pipeline, and true Layer-0 overlapped PLE NVMe prefetch. **With 100.00% bit-exact BF16 Indexer (`512/512` recall)**:
  - Real 128K–146K non-repetitive cold prefill reaches **`5,020.9–5,134.5 tok/s`** (**`+91.7%`** over `v0.1`'s `2,618.8 tok/s`);
  - End-to-end HTTP cold prefill reaches **`5,774.9 / 5,404.4 / 5,183.6 tok/s`** at 24K / 96K / 140K;
  - Full 260K cold prefill hits **`4,757.5 tok/s`** (`54.7 s` TTFT), with **260K solo decode at `60.6 tok/s` pure (`+25.2%`) / `105.7 tok/s` with DFlash2**; **100% overlapped `2 × 146K` concurrent Code decode hits `176.9 agg tok/s` (`79.2 + 97.7 tok/s`), virtually zero degradation vs short context**!
- **Zero-Compromise Precision & Lower VRAM**: Removed all lossy sparse-index approximations (unconditional 100% bit-exact BF16 indexing). Defaulted to **FP8 DFlash2 + shared FP8 `lm_head`** (`PICO_DF2_NVFP4=0`), avoiding extra NVFP4 drafter quantization while running faster across every workload and saving **`170 MiB` VRAM**. Verified on standard local LLM benchmarks (thinking OFF): **HumanEval 164/164 `93.90% Pass@1` (`210.7 tok/s`)** and **GSM8K 100 `98.0%` (`164.7 tok/s`)**.
- **Hardware-Ceiling DRAM Bandwidth + Tuned `4/6/8`-Way Concurrency**: Native 256-bit `ld/st.global.v8.u32` saturates Thor's **`263.2 GB/s`** LPDDR5X ceiling (`96–98%` utilization at `B=4/8` without DFlash2). Lowered `cuBLASLt` `tcgen05` FP8 to `M>=48` (`VER6 -17.1%`), extended 1-CTA fused MoE TopK+Scatter to `T<=64`, and calibrated `B=5..8` adaptive `blk`: pure Code 4/6/8-way hits **`254.8 / 252.8 / 278.0 agg tok/s`**, 8-way JSON hits **`433.8 agg tok/s`**, and 8-way realistic Pi Coding Agent (`~16K` ctx + 6 tools + `99.4%` cache hit) sustains **`271.5 agg tok/s` (`0.50 s` TTFT)**.
- **Up to `8 × 262,144` Static Concurrent Context (`2.1M` Total Positions)**: In-slot GPU Prefix Cache + cross-slot D2D prefix clone + 3-tier eviction protection (`7/7` tests at `max_logit_diff = 0.000000`), leaving **`2.81 / 48.00 GiB` GPU free** at `8×262K`, with `BREQ` binary IPC, OpenAI `/v1/chat/completions` + `/v1/responses`, GPU penalty sampling, and native **Claude Code** (`/v1/messages`) support.

---

## Benchmarks on NVIDIA DRIVE Thor (`v0.2.1`)

### Hardware & Default Service Configuration

| Parameter | Value |
| --- | --- |
| **SoC / GPU** | NVIDIA DRIVE Thor — Blackwell `sm_110a`, 14 SMs @ 1.53 GHz, 24 MiB L2, 228 KiB SMEM/SM, 512 TMEM cols |
| **Memory & HugePages** | `58.68 GiB` unified LPDDR5X / `42.50 GiB` GPU HugePages (`vm.nr_hugepages=21760`, 0 swap; full sizing table below) |
| **Measured DRAM Bandwidth** | `238.6 GB/s` (128-bit `uint4`) / **`263.2 GB/s`** (native 256-bit `ld/st.global.v8.u32`) |
| **Target Model** | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (`--dense-dtype fp8 --kv-dtype fp8`) |
| **Speculative Drafter** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (original precision default, `0.000` AL loss, 100% bit-exact parity) |
| **Optional Abliteration LoRA** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA) (exact FP32 rank-2 orthogonal projection, `416 KiB` VRAM, 0 overhead) |
| **Default Concurrency & Footprint** | **`4 × 262,144`** KV + GPU Prefix Cache (`2 Tip + 4 Anchor`, `20.51 GiB` weights + `12.50 GiB` slots = `33.01 GiB` GPU, **`7.66 GiB` GPU free**; **`~13 GiB` host `MemAvailable`**) |

### 1. Standardized End-to-End HTTP Benchmarks (DFlash2 ON + LoRA + `4×262K` + 100% Exact BF16 Indexer)

Measured via `scripts/thor_bench.py` against the live `v0.2` HTTP server:

| Benchmark | Prompt / Output | No-Thinking (`enable_thinking=false`, `t=0`) | Default Thinking (`enable_thinking=true`, `t=0`) | Production Stochastic (`temp=1.0, top_k=20, top_p=0.95`) | Correctness |
| --- | --- | ---: | ---: | ---: | --- |
| **`code_1x`** (C++17 LRU cache) | 56 / 320 tok | **`164.3 tok/s`** (TTFT `0.092 s`) | **`120.1 tok/s`** (TTFT `0.188 s`) | — | PASS |
| **`prose_1x`** (250-word technical essay) | 56 / 320 tok | **`81.3 tok/s`** (TTFT `0.091 s`) | **`74.8 tok/s`** (TTFT `0.107 s`) | — | PASS |
| **`struct_1x`** (12-record JSON array) | 61 / 320 tok | **`206.6 tok/s`** (TTFT `0.095 s`) | **`137.6 tok/s`** (TTFT `0.119 s`) | — | PASS |
| **`code_4x`** (4× concurrent Python) | 4×49 / 1,024 tok | **`226.9 agg tok/s`** (`4.51 s`) | **`193.3 agg tok/s`** (`5.30 s`) | **`180.8 agg tok/s`** (`5.66 s`, thinking) | 4/4 PASS |
| **`struct_4x`** (4× concurrent JSON) | 4×61 / 1,024 tok | **`311.7 agg tok/s`** (`3.29 s`, `86–93`/slot) | — | — | 4/4 PASS |
| **`prefill_24k`** (23.6K cold prefill) | 23,583 / 25 tok | Prefill **`5,774.9 tok/s`** (TTFT `4.08 s`) | Prefill **`5,520.8 tok/s`** · Decode **`131.5 tok/s`** | — | `ALPHA-9042-THOR` exact |
| **`prefill_96k`** (94.1K cold prefill) | 94,147 / 31 tok | Prefill **`5,404.4 tok/s`** (TTFT `17.42 s`) | Prefill **`5,318.4 tok/s`** · Decode **`106.1 tok/s`** | — | `OMEGA-7731-BLACKWELL` exact |
| **`prefill_140k`** (140K cold prefill) | 140,066 / 12 tok | Prefill **`5,183.6 tok/s`** · Decode **`117.5 tok/s`** (TTFT `27.02 s`) | — | — | `EMERALD-5021-V02` exact |
| **`prefill_260k`** (260K real corpus*) | 260,280 / 64 tok | Prefill **`4,752.4–4,757.5 tok/s`** · Decode **`105.7 tok/s`** (DFlash2, `AL=3.37`) / **`60.6 tok/s`** (pure) | — | — | `COBALT-7391-ALPHA` exact |

*\*`prefill_260k` measured directly on the engine over a real 260K corpus (HTTP E2E cold prefill on the same corpus: `4,698.0 tok/s`, TTFT `55.4 s`).*

### 2. Multi-Slot Code, Pi Coding Agent & `2 × 146K` Heavy-Context Concurrency (`v0.2.1`, Isolated `8×262K`)

Measured on an isolated localhost-only `8×262K` instance (FP8 DFlash2 + LoRA + `PICO_PLE_CACHE_MB=1024`, `2.81 / 48.00 GiB` GPU free, zero external traffic):

**(a) Pure Code Concurrency (`512` output tokens/slot, `temp=0.0`)**

| Concurrency | Mode | Aggregate Decode (`tok/s`) | End-to-End Wall (`tok/s`) | Per-Slot Median (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2-way** | No-Thinking | **`164.3`** | `136.9` | **`82.2`** | `0.27 s` |
| **4-way** | No-Thinking | **`254.8`** | `235.9` | **`64.1`** | `0.26 s` |
| **6-way** | No-Thinking | **`252.8`** | `234.1` | **`40.8`** | `0.32 s` |
| **8-way** | No-Thinking | **`278.0`** | `257.5` | **`35.0`** | `0.39 s` |
| **4 / 6 / 8-way** | Thinking ON | **`218.8 / 211.8 / 241.0`** | `205.2 / 202.6 / 229.2` | **`54.3 / 34.9 / 30.0`** | `0.25–0.39 s` |
| **8-way JSON** | No-Thinking (`256 tok`) | **`433.8`** | `386.4` | **`54.6`** | `0.46 s` |

**(b) Realistic Pi Coding Agent Concurrency (`~16K` repo context + 6 real tool schemas per agent)**

Turn 1 validates 100% tool calling (`4/4`, `6/6`, `8/8`); Turn 2 hits **`99.1%–99.4%`** GPU prefix cache and streams `512` tokens of complete C++20 patches & unit tests:

| Concurrent Agents | Sampling Mode | Prefix Cache Hit | TTFT p50 | Aggregate Decode (`tok/s`) | Per-Agent Median (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agents** | Greedy / No-Thinking | `99.1%` | **`0.43 s`** | **`224.0`** | **`55.9`** |
| **6 Agents** | Greedy / No-Thinking | `99.4%` | **`0.42 s`** | **`239.5`** | **`37.2`** |
| **8 Agents** | Greedy / No-Thinking | `99.4%` | **`0.50 s`** | **`271.5`** | **`32.5`** |
| **8 Agents (Prod)** | `temp=0.6` / Thinking ON | `99.4%` | **`0.51 s`** | **`233.9`** | **`29.0`** |

**(c) True 100% Overlapped `2 × 146K` (>128K) Concurrent Decode**

Both slots load independent ~146K repository contexts first (cold prefill **`5,134 tok/s`**, `28.5 s`/slot), then launch `512`-token generation simultaneously so both decode concurrently at `146K` context:

| Workload | Slot 0 (`146.2K` ctx) | Slot 1 (`146.8K` ctx) | Aggregate Decode | vs Short-Context 2-Way |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K Pure Code** (No-Thinking) | **`79.2 tok/s`** (TTFT `0.19 s`) | **`97.7 tok/s`** (TTFT `0.41 s`) | **`176.9 tok/s`** (`~88.5`/slot) | **~Zero degradation** (`82.2`/slot short) |
| **2 × 146K Prose / Analysis** (No-Thinking) | **`53.3 tok/s`** | **`48.1 tok/s`** | **`101.4 tok/s`** (`~50.7`/slot) | QSA Top-512 sparse + $O(1)$ GDN state |

### 3. Long-Context Prefill & 260K Decode Scaling (100.00% Lossless Precision)

| Workload | `v0.1` Baseline | **`v0.2` (Exact BF16 Indexer, `100.00%` 512/512 Recall)** | Speedup |
| --- | ---: | ---: | ---: |
| **128K Real Non-Repetitive Cold Prefill** (`131,072` tok) | `2,618.8 tok/s` (`50.05 s`) | **`5,020.9 tok/s`** (`26.11 s`) | **`+91.7%`** |
| **260K Real Cold Prefill** (`260,280` tok) | `~2,500 tok/s` (`>100 s`) | **`4,757.5 tok/s`** (`54.71 s`) | **`~+90%`** |
| **260K Pure Target Decode** (`B=1`, `--no-dflash`) | `48.4 tok/s` (`20.6 ms/tok`) | **`60.6 tok/s`** (`16.5 ms/tok`) | **`+25.2%`** |
| **260K DFlash2 Speculative Decode** (`B=1`, `64 tok`) | — | **`105.7 tok/s`** (`AL=3.368`) | **100+ tok/s @ 260K** |

> **Zero-Compromise Precision Policy**: This engine strictly prioritizes lossless accuracy with no lossy sparse-index approximations or extra weight down-quantization. Sparse indexing is unconditionally **100.00% bit-exact BF16 (`512/512` Top-512 recall)**, and `tcgen05` Flash-Sparse-4 V4 accumulates in full FP32 TMEM (`max_err = 0.00073`).

### 4. Hardware Memory-Bandwidth Roofline (Pure Decode Without Speculative Decoding)

Without speculative decoding (`--no-dflash`), decoding is strictly bound by NVIDIA DRIVE Thor's measured 256-bit LPDDR5X ceiling (**`263.2 GB/s`**). The table below compares exact per-step memory traffic against measured CUDA Graph latencies — **4-way and 8-way concurrency already reach `96–98%` of physical DRAM bandwidth**, leaving virtually no further headroom for pure non-speculative decoding:

| Concurrency | Bytes Read / Step (Weights + GDN State) | `263.2 GB/s` Physical Ceiling | Measured (`--profile`) | DRAM Utilization | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`B=1` Solo** | **`~3.05 GB`** (dense/LM `2.35` + 8 experts `0.57` + GDN `0.13`) | `11.6 ms` (`86.3 tok/s`) | **`13.51 ms` (`74.0 tok/s`)** | **`85.8%`** | `LM Head 99.6%`, `GDN 98%`; remaining `~1.9 ms` in `HC4×80` & `MoE T=1` |
| **`B=4` Concurrent** | **`~5.02 GB`** (~30 experts `2.12` + dense/LM `2.40` + 4×GDN `0.50`) | `19.1 ms` (`210 agg`) | **`19.42 ms` (`206 agg`)** | **`98.2%`** | **At hardware bandwidth ceiling** |
| **`B=8` Concurrent** | **`~7.29 GB`** (~55 experts `3.89` + dense/LM `2.40` + 8×GDN `1.00`) | `~25.0 ms` (`~320 agg`) | **`25.93 ms` (`309 agg`)** | **`~96–98%`** | **At hardware bandwidth ceiling**; higher throughput requires speculative amortization (DFlash2) |

### 5. Static CUDA Graph Kernel Profiler (`--profile`, `v0.1` vs `v0.2.1`)

| Stage | `v0.1` | **`v0.2.1` (Current)** | Notes |
| --- | ---: | ---: | --- |
| **`PREFILL_2048`** (`T=2048` full chunk) | `400.33 ms` (`5,116 tok/s`) | **`348.96 ms` (`5,869 tok/s`)** | **`+14.7%`** (`tcgen05` Flash V4 + 4-stream MoE + GDN/HC4) |
| **`DECODE_T1`** (`B=1` CUDA Graph, no DFlash2) | `13.68 ms` (`73.1 tok/s`) | **`13.52 ms` (`74.0 tok/s`)** | Layer-0 overlapped PLE + full `v8` stack |
| **`VERIFY_T8 + DFlash2_draft7`** (`B=1`) | `21.09 + 3.46 = 24.55 ms` | **`21.82 + 3.43 = 25.25 ms`** | Default lossless FP8 DFlash2 + shared `lm_head` |
| **`BATCH4 DEC1`** (`B=4, blk=1, T=4`) | `20.22 ms` (`198 agg`) | **`19.39 ms` (`206 agg tok/s`)** | 1-CTA fused MoE TopK+Scatter + `v8` GateUp |
| **`BATCH4 VER4 + DF4`** (`B=4, blk=4, T=16`) | `31.54 + 4.03 = 35.57 ms` | **`31.04 + 4.18 = 35.22 ms`** | FP8 DFlash2 beats NVFP4 by `-1.1 ms` (`COMMIT4=2.30 ms` hidden) |
| **`BATCH4 VER8_G / VER8_STOCH`** (`B=4, T=32`) | `56.67 / 57.16 ms` | **`55.12 / 55.56 ms` (`+0.43 ms` GPU topk)** | `DF8` reduced to **`8.71 ms`** (`-1.97 ms`) |
| **`BATCH8 DEC1`** (`B=8, blk=1, T=8`) | — | **`25.94 ms` (`308 agg tok/s`)** | `8×262K` native static graph (`96–98%` DRAM ceiling) |
| **`BATCH8 VER4 + DF4` / `VER6 + DF6`** | — | **`66.77 ms` / `76.66 ms`** | `cuBLASLt M>=48` cuts `VER6` `79.96→66.25 ms` (`-17.1%`) |
| **`BATCH8 VER8_G / VER8_STOCH`** (`B=8, T=64`) | — | **`76.72 / 77.56 ms` (`+0.84 ms` GPU topk)** | `DF8 = 10.78 ms` + `T<=64` fused MoE routing |

### 6. Quality Benchmarks, Verification & Production Stability

| Verification / Production Metric | Measured Result |
| --- | --- |
| **OpenAI HumanEval (164/164 real Python unit tests)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`154 / 164 = 93.90% Pass@1`**, single-stream avg **`210.7 tok/s`** |
| **GSM8K (100 problems)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`98 / 100 = 98.0% Exact Match`**, single-stream avg **`164.7 tok/s`** |
| **`--test-kernels`** (58 `sm_110a` PTX / `tcgen05` / MMA / WY / QSA / NVFP4 / GPU Penalties / HC4 `v2` self-tests) | **58/58 PASS**, 0 compiler warnings, 0 register spills |
| **`--test-parity`** (greedy DFlash2 ON vs OFF) & **`--test-batch4`** (`blk=8`) | **100% bit-exact** (11/11 solo, 4/4 concurrent slots bit-exact vs solo) |
| **`--test-prefix-cache`** (7/7: Aligned Tip, Unaligned `pos%4==1`, Anchor retry, Cancel-Resume, Dense-exact, **Cross-slot D2D clone**, **3-tier eviction**) | **7/7 PASS**, `max_logit_diff = 0.000000`, `cos = 1.00000000` |
| **QSA Sparse Indexer Top-512 Recall** (default `IDX=6`) | **`100.00%` (512/512)** bit-exact vs full BF16; `tcgen05` Flash V4 uses FP32 TMEM (`max_err = 0.00073`) |
| **20.9K Multi-Turn Prefix Cache TTFT** | `5.44 s → 0.177 s` direct (**`30.7×`**) · `4,847 ms → 98 ms` via gateway (**`49.5×`**) |
| **Live Multi-Hour Claude Code Workload** (`112K–173K` context, 300+ turns) | **`96.8%–99.2%`** cache hit rate · `pf_p50 = 356–574 ms` · `/health 7.8–11.3 ms` · `0` nvmap/OOM errors |

---

## Thor HugePages Sizing Guide (Required on DRIVE OS)

On DRIVE OS RT kernels (`58.68 GiB` usable unified RAM, `2 MiB` HugePages), `nvmap_page_pool` does not shrink back to host RAM after allocation. **Always reserve `vm.nr_hugepages` before running long contexts** to keep the GPU carveout bounded and prevent host OOM:

| Tier | Concurrency × Context | Recommended `vm.nr_hugepages` | GPU Carveout (`2 MiB/page`) | Engine GPU Usage (Weights+DFlash2+KV) | GPU Free | Recommended `PICO_PLE_CACHE_MB` | Host `MemAvailable` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Lightweight (Single User)** | `1 × 262,144` | **`16384`** | `32.00 GiB` | `~23.8 GiB` | `~8.2 GiB` | `2048` (default) | `~23 GiB` |
| **Recommended Default** | **`4 × 262,144`** (`1.05M` pos) | **`21760`** | **`42.50 GiB`** | **`33.01 GiB`** (`2 Tip + 4 Anchor`) | **`7.66 GiB`** | `2048` (default) | **`~13.0 GiB`** |
| **Max Concurrency (2M+ ctx)** | **`8 × 262,144`** (`2.10M` pos) | **`24576`** | **`48.00 GiB`** | **`~45.19 GiB`** (auto `1 Tip + 1 Anchor`) | **`2.81 GiB`** | **`1024`** (recommended) | **`~7.3 GiB`** |

Apply HugePages in one command (default `4×262K`; use `24576` for `8×262K`):

```bash
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
cat /proc/sys/vm/nr_hugepages && free -h
```

---

## One-Paste Coding Agent Quickstart Prompt

Using **Claude Code / Codex / OpenClaw / Cursor** on your NVIDIA DRIVE Thor? Paste the prompt below directly to automate the entire `v0.2.1` setup, HugePages configuration, weight download, build, self-tests, and `systemd` service launch:

```text
Please deploy and verify pico-thor-qwen4 v0.2.1 (Qwen4-35B-A3B-NVFP4 + DFlash2) on this NVIDIA DRIVE Thor (sm_110a) machine step by step:

1. Check environment: verify CUDA (sm_110a support), g++, python3, free disk space (~25 GB needed), and RAM (`free -h`).
2. Clone & install Python dependency:
   git clone --branch v0.2.1 https://github.com/tu95/pico-thor-qwen4.git
   cd pico-thor-qwen4
   pip install -r requirements.txt
3. Download raw Hugging Face Safetensors weights (no conversion needed):
   mkdir -p models
   huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
   huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
4. Configure Thor HugePages (important on DRIVE OS):
   - Default 4x262K tier: sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
   - For 8x262K tier: sudo PICO_HUGEPAGES=24576 ./ensure_hugepages.sh (and pass PICO_MAX_SLOTS=8 PICO_PLE_CACHE_MB=1024)
   - For 1x262K tier: sudo PICO_HUGEPAGES=16384 ./ensure_hugepages.sh (and pass PICO_MAX_SLOTS=1)
   Verify `cat /proc/sys/vm/nr_hugepages`.
5. Build & run lossless verification (keep 100% exact BF16 Indexer & original DFlash2 defaults):
   make -j$(nproc)
   ./build/pico-qwen4 --test-kernels
   ./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dense-dtype fp8 --kv-dtype fp8 --test-parity --max-tokens 128
   Confirm 58/58 kernel tests and 100% bit-exact parity PASS.
6. Install & start systemd service on port 8000 (default 4x262K):
   PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
   PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
   PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 PICO_PORT=8000 \
   ./install_service.sh
   (Pass PICO_EXTRA_PATH, PICO_EXTRA_LD_LIBRARY_PATH, and PICO_PYTHON if CUDA/Python live in non-standard paths.)
7. Verify health & run benchmark:
   curl -s http://127.0.0.1:8000/health
   python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
   Report service health, HugePages/RAM headroom, and measured speeds.
```

---

## Manual Deployment Guide (NVIDIA DRIVE Thor)

### Step 1: Prerequisites

- **Hardware**: NVIDIA DRIVE Thor (`sm_110a`, 64 GiB unified memory supports `4×262K` or `8×262K`)
- **Toolchain**: CUDA Toolkit 12.8+ / 13.x (`nvcc` supporting `sm_110a`), `g++` (C++20 + OpenMP)
- **Python**: Python 3.10+ with `tiktoken` only (no PyTorch or `transformers`):

```bash
pip install -r requirements.txt
```

### Step 2: Download Raw Hugging Face Weights (Zero Conversion)

```bash
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir models/Qwen4-35B-A3B-NVFP4

# Strongly recommended: DFlash2 speculative drafter (~2x decode speedup, 100% bit-exact greedy parity)
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/Qwen4-35B-A3B-Dflash2

# Optional: Rank-2 orthogonal abliteration LoRA (416 KiB VRAM, toggled via PICO_LORA_DIR)
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### Step 3: Build & Verify

```bash
make -j$(nproc)

# 1) 58 sm_110a PTX / kernel unit tests (no weights required)
./build/pico-qwen4 --test-kernels

# 2) Verify 100% bit-exact greedy parity (DFlash2 ON vs OFF)
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-parity --max-tokens 128

# 3) Verify 7/7 bit-exact GPU prefix cache (incl. cross-slot D2D clone & 3-tier eviction)
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-prefix-cache

# 4) Run per-component CUDA Graph profiler (B=1 / B=4 / B=8 + PREFILL_2048)
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --max-slots 8 --max-context 4096 --profile
```

### Step 4: Configure HugePages & Launch Service

```bash
# 1) Reserve HugePages (default 4x262K -> 21760; 8x262K -> 24576)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh

# 2) Interactive foreground launch
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_DENSE_DTYPE=fp8 PICO_KV_DTYPE=fp8 \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_PORT=8000 \
./serve-qwen4.sh

# 3) Or install as a production systemd service (auto-restart + HugePages guard + 64 MiB journald cap)
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh
```

*(For `8×262K`, set `PICO_MAX_SLOTS=8 PICO_HUGEPAGES=24576 PICO_PLE_CACHE_MB=1024`. Add `PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA"` for the optional LoRA, and `PICO_EXTRA_PATH` / `PICO_EXTRA_LD_LIBRARY_PATH` / `PICO_PYTHON` if your CUDA or Python lives in a custom directory.)*

### Step 5: API Usage & Reproducing Benchmarks

```bash
# Health check
curl http://127.0.0.1:8000/health

# OpenAI Chat Completions (/v1/responses and /v1/responses/input_tokens also supported)
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a C++17 LRU cache."}],
    "max_tokens": 512,
    "stream": true
  }'

# Anthropic Messages API (Claude Code compatible)
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="local-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude

# Reproduce the standardized HTTP benchmark suite
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --out bench_think.json
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking --out bench_nothink.json
```

---

## Architecture & Engineering Highlights

1. **Blackwell `sm_110a` 5th-Gen `tcgen05` UMMA + TMEM Flash-Sparse-4 V4 (`src/kernels/qsa.cu`)**:
   - Full FP32 TMEM accumulation, 2-tile producer prologue, direct zero-hash/zero-sort union builder (`16.0 ms → 1.66 ms`), and 100% bit-exact BF16 Lazy Tiled Indexer; 260K decode uses a 256-bit `v8` MMA scorer + warp-uniform 8-elem/thread Top-512 radix selector (barriers cut from `2,048 → ~35`).
2. **4-Stream L2-Resident `tcgen05` NVFP4 MoE & Fused `v8` Decode (`src/kernels/moe_nvfp4.cu`)**:
   - Prefill executes a 4-stream `tcgen05` NVFP4 pipeline with overlapped shared expert; Decode/Verify (`T=1..64`) fuses TopK8+Count+Prefix+Scatter into 1 CTA, uses native 256-bit `v8` GateUp, and performs zero-atomic deterministic tree reduction.
3. **2 GiB 2-Way PLE Userspace Cache + True Overlapped Layer-0 Prefetch (`src/safetensors.cpp`, `src/engine.cu`)**:
   - Streams Layer-1 PLE n-gram rows via `O_DIRECT` + 4 KiB page coalescing at **0 VRAM**, spawning `ple_prefetch_th` ahead of `forward_target()` to hide chunk NVMe I/O down to `0.0–0.1 ms`.
4. **Exact-FP32 2-Row `v8.u32` GDN WY-8 & Persistent Chunk-64 Prefill (`src/kernels/gdn.cu`)**:
   - Single-pass FP32 `S_state` streaming (`3.8e-6` error) with zero TF32 acceptance-length drift.
5. **Production Continuous-Batching Daemon & HTTP Server (`src/main.cu`, `server.py`)**:
   - Unified `B=1..8` split static CUDA Graphs across any slot permutation, batch-adaptive DFlash2 block length (`PICO_BATCH_BLK={auto,1,4,6,8}`), GPU exact Radix Top-K & penalty sampling, cross-slot D2D prefix clone + 3-tier eviction protection, `BREQ` binary IPC, 4 s SSE keepalives, and instant disconnect cancellation.

---

## Ongoing Optimization & Roadmap (TODO)

This project is under continuous active optimization. Upcoming research items on our TODO list:

- [ ] **Evaluate [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)** *(not yet researched)*: investigate whether this DMTP variant improves inference throughput, speculative acceptance rate, and overall usability on Thor.
- [ ] **Evaluate [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)** *(not yet researched)*: investigate potential inference speed, quality, and practical usability gains from the Loop4-HC architecture.
- [ ] **Multi-hour `8 × 262K` soak testing & further multi-slot scheduling tuning** under `24576` HugePages.

---

## Acknowledgements

- Special thanks to **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)** — this project was directly inspired by and built referencing `pico-dgx-ds4`'s pure-CUDA, zero-framework philosophy and engineering design, adapted and deeply optimized for NVIDIA DRIVE Thor (`sm_110a`) and Qwen4-35B-A3B.
- Thanks to [`RadixArk`](https://huggingface.co/RadixArk) for releasing `Qwen4-35B-A3B-NVFP4` and `Qwen4-35B-A3B-Dflash2`, and to [`OpenUncensored`](https://huggingface.co/OpenUncensored) for the optional orthogonal abliteration LoRA.

---

## License

[MIT](LICENSE)
