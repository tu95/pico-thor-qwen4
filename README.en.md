![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="DEPLOY_AGENT.md">Agent Auto-Deploy Playbook</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.2.1">Release v0.2.1</a>
</p>

# pico-thor-qwen4

A from-scratch, zero-PyTorch, zero-`transformers`, pure CUDA C++ / PTX (`sm_110a`) inference engine and production HTTP server for **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2`** on **NVIDIA DRIVE Thor** (Blackwell embedded SoC) — loading raw Hugging Face Safetensors directly with **100% bit-exact BF16 sparse indexing** and up to **`8 × 262K`** static concurrent slots.

---

## One-Sentence Auto-Deploy (Paste to Your Coding Agent)

Paste this single sentence into **Claude Code / Codex / OpenClaw / Cursor** on your Thor machine — your agent will fetch [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md) and automatically run environment checks, HugePages setup, weight download, lossless verification, and `systemd` deployment:

```text
Read and strictly follow https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md to deploy and verify pico-thor-qwen4 on this NVIDIA DRIVE Thor machine (default 4×262K; use 8×262K if I specify 8 slots).
```

---

## Benchmarks on NVIDIA DRIVE Thor (`8×262K` · 100% Lossless Defaults)

![pico-thor-qwen4 benchmark overview](assets/benchmarks-en.png)

### 1. Single-Stream & 4-Way Concurrent Decode (All Sampling Modes, Default FP8 DFlash2 + LoRA)

| Workload | Output | No-Thinking (`t=0`) | Thinking ON (`t=0`) | Production Stochastic (`temp=1.0, top_k=20, top_p=0.95`) | Check |
| --- | ---: | ---: | ---: | ---: | --- |
| **Solo Code (`code_1x`)** | 320 tok | **`164.3 tok/s`** | **`157.6 tok/s`** | **`126.7 tok/s`** | PASS |
| **Solo Prose (`prose_1x`)** | 320 tok | **`81.3 tok/s`** | **`84.6 tok/s`** | **`74.7 tok/s`** | PASS |
| **Solo JSON (`struct_1x`)** | 320 tok | **`206.6 tok/s`** | **`153.0 tok/s`** | **`152.7 tok/s`** | PASS |
| **4-Way Code (`code_4x`)** | 4×512 / 4×256 | **`254.8 dec`** (`235.9 wall`) | **`230.9 dec`** (`204.8 wall`) | **`229.8 dec`** (`214.7 wall`) | 4/4 PASS |
| **4-Way JSON (`struct_4x`)** | 4×256 tok | **`317.0 dec`** (`289.2 wall`) | **`273.0 dec`** (`243.3 wall`) | **`276.6 dec`** (`233.0 wall`) | 4/4 PASS |

### 2. High-Concurrency Code & Realistic Pi Coding Agent (Isolated `8×262K`)

**(a) Pure Code Concurrency (`512` output tokens/slot, `temp=0.0`)**

| Concurrency | Mode | Aggregate Decode (`tok/s`) | End-to-End Wall (`tok/s`) | Per-Slot Median (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2-way** | No-Thinking | **`164.3`** | `136.9` | **`82.2`** | `0.27 s` |
| **4-way** | No-Thinking | **`254.8`** | `235.9` | **`64.1`** | `0.26 s` |
| **6-way** | No-Thinking | **`252.8`** | `234.1` | **`40.8`** | `0.32 s` |
| **8-way** | No-Thinking | **`278.0`** | `257.5` | **`35.0`** | `0.39 s` |
| **4 / 6 / 8-way** | Thinking ON | **`218.8 / 211.8 / 241.0`** | `205.2 / 202.6 / 229.2` | **`54.3 / 34.9 / 30.0`** | `0.25–0.39 s` |
| **8-way JSON** | No-Thinking (`256 tok`) | **`433.8`** | `386.4` | **`54.6`** | `0.46 s` |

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
| **`24K`** | `23,599 tok` | **`5,682.3 tok/s`** | `4.15 s` | **`77.2 tok/s`** | **`101.4 tok/s`** | `ALPHA-9042-THOR` exact |
| **`34K`** | `34,170 tok` | **`5,373.6 tok/s`** | `6.36 s` | **`75.8 tok/s`** | **`108.8 tok/s`** | Exact match |
| **`136K`** | `136,414 tok` | **`5,145.9 tok/s`** | `26.51 s` | **`76.8 tok/s`** | **`83.5 tok/s`** | Exact match |
| **`205K`** | `204,576 tok` | **`4,961.1 tok/s`** | `41.24 s` | **`60.7 tok/s`** | **`90.6 tok/s`** | Exact match |
| **`256K`** | `256,414 tok` | **`4,825.3 tok/s`** | `53.14 s` | **`67.5 tok/s`** | **`93.1 tok/s`** | `COBALT-7391-ALPHA` exact |

*Note: At 260K context, peak solo decode with DFlash2 reaches **`105.7 tok/s`** (pure target `--no-dflash`: **`60.6 tok/s`**).*

**(b) True 100% Overlapped `2 × 146K` (>128K) Concurrent Decode**

Both slots load distinct ~146K repository contexts first (cold prefill **`5,134 tok/s`**, `28.5 s`/slot), then launch `512`-token generation simultaneously:

| Workload | Slot 0 (`146.2K` ctx) | Slot 1 (`146.8K` ctx) | Aggregate Decode | Behavior |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K Pure Code** (No-Thinking) | **`79.2 tok/s`** (TTFT `0.19 s`) | **`97.7 tok/s`** (TTFT `0.41 s`) | **`176.9 tok/s`** (`~88.5`/slot) | **~Zero drop** vs short-context 2-way (`82.2`/slot) |
| **2 × 146K Prose / Analysis** (No-Thinking) | **`53.3 tok/s`** | **`48.1 tok/s`** | **`101.4 tok/s`** (`~50.7`/slot) | QSA Top-512 sparse + $O(1)$ GDN state |

### 4. Hardware Memory-Bandwidth Roofline (Pure Decode Without Speculative Decoding)

Without speculative decoding (`--no-dflash`), decoding is bounded by Thor's measured 256-bit LPDDR5X ceiling (**`263.2 GB/s`**). **4-way and 8-way concurrency already reach `96–98%` of physical DRAM bandwidth**:

| Concurrency | Bytes Read / Step (Weights + GDN State) | `263.2 GB/s` Physical Ceiling | Measured | DRAM Utilization | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`B=1` Solo** | **`~3.05 GB`** (dense/LM `2.35` + 8 experts `0.57` + GDN `0.13`) | `11.6 ms` (`86.3 tok/s`) | **`13.52 ms` (`74.0 tok/s`)** | **`85.8%`** | `LM Head 99.6%`, `GDN 98%`; remainder in `HC4×80` & `MoE T=1` |
| **`B=4` Concurrent** | **`~5.02 GB`** (~30 experts `2.12` + dense/LM `2.40` + 4×GDN `0.50`) | `19.1 ms` (`210 agg`) | **`19.39 ms` (`206 agg`)** | **`98.2%`** | **At hardware bandwidth ceiling** |
| **`B=8` Concurrent** | **`~7.29 GB`** (~55 experts `3.89` + dense/LM `2.40` + 8×GDN `1.00`) | `~25.0 ms` (`~320 agg`) | **`25.94 ms` (`308 agg`)** | **`~96–98%`** | **At hardware bandwidth ceiling**; higher speed requires DFlash2 |

### 5. Standard Quality Evals & Zero-Compromise Verification

| Evaluation / Check | Measured Result |
| --- | --- |
| **OpenAI HumanEval (164/164 unit tests)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`154 / 164 = 93.90% Pass@1`**, avg **`210.7 tok/s`** |
| **GSM8K (100 problems)** (`enable_thinking=false, temp=0.0`, FP8 DFlash2 + LoRA) | **`98 / 100 = 98.0% Exact Match`**, avg **`164.7 tok/s`** |
| **QSA Sparse Indexer Top-512 Recall** (unconditional BF16, zero lossy approximations) | **`100.00%` (512/512)**; `tcgen05` Flash-Sparse-4 V4 accumulates in FP32 TMEM (`max_err = 0.00073`) |
| **`--test-kernels`** (58 `sm_110a` PTX / `tcgen05` / MMA / WY / QSA / NVFP4 self-tests) | **58/58 PASS**, 0 compiler warnings, 0 register spills |
| **`--test-parity`** (greedy DFlash2 ON vs OFF) & **`--test-batch4`** (`blk=8`) | **100% bit-exact** (11/11 solo, 4/4 concurrent slots bit-exact vs solo) |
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
| **Max Concurrency** | **`8 × 262,144`** (`2.10M` pos) | **`24576`** | **`48.00 GiB`** | **`~45.19 GiB`** (auto `1 Tip + 1 Anchor`) | **`2.81 GiB`** | **`1024`** (recommended) | **`~6.1 GiB`** |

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
pip install -r requirements.txt  # tiktoken only (no PyTorch / transformers)

mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# Optional: Rank-2 orthogonal abliteration LoRA (416 KiB VRAM)
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### 2. Build, Verify & Launch Production `systemd` Service

```bash
make -j$(nproc)

# 58 kernel tests + 100% bit-exact greedy parity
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

- **Hardware & Defaults**: NVIDIA DRIVE Thor (Blackwell `sm_110a`, 14 SMs @ 1.53 GHz, 24 MiB L2, 228 KiB SMEM/SM, 512 TMEM cols, **`263.2 GB/s`** measured 256-bit LPDDR5X), `--dense-dtype fp8 --kv-dtype fp8`, default **FP8 DFlash2 + shared FP8 `lm_head`** (`PICO_DF2_NVFP4=0`, zero extra drafter quantization, `-170 MiB` VRAM).
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4 (`src/kernels/qsa.cu`)**: Full FP32 TMEM accumulation, direct zero-hash/zero-sort union builder, unconditional 100% bit-exact BF16 262K sparse indexing, plus 256-bit `v8` MMA scorer and warp-uniform radix Top-512 selector for 260K decode.
- **4-Stream L2-Resident `tcgen05` NVFP4 MoE & Fused `v8` Decode (`src/kernels/moe_nvfp4.cu`)**: 4-stream `tcgen05` NVFP4 prefill with overlapped shared expert; `T=1..64` 1-CTA fused TopK8+Count+Prefix+Scatter, native 256-bit `v8` GateUp, zero-atomic tree reduction, and `cuBLASLt` `tcgen05` FP8 lowered to `M>=48`.
- **2-Way PLE Userspace Cache + True Overlapped Layer-0 Prefetch (`src/safetensors.cpp`, `src/engine.cu`)**: Streams Layer-1 PLE n-gram rows via `O_DIRECT` + 4 KiB page coalescing at **0 VRAM**, overlapping NVMe I/O with Layer 0.
- **Exact-FP32 GDN & Production Continuous-Batching Daemon (`src/kernels/gdn.cu`, `src/main.cu`, `server.py`)**: FP32 2-Row `v8.u32` GDN WY-8 + persistent Chunk-64 prefill; unified `B=1..8` split static CUDA Graphs, batch-adaptive DFlash2 block length, GPU exact Radix Top-K & penalty sampling, cross-slot D2D prefix clone + 3-tier eviction protection, `BREQ` binary IPC, 4 s SSE keepalives, and instant disconnect cancellation.

---

## Ongoing Optimization & Roadmap (TODO)

- [ ] **Evaluate [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)** *(not yet researched)*: investigate whether this DMTP variant improves inference throughput, speculative acceptance rate, and overall usability on Thor.
- [ ] **Evaluate [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)** *(not yet researched)*: investigate potential inference speed, quality, and practical usability gains from the Loop4-HC architecture.
- [ ] **Multi-hour `8 × 262K` soak testing & multi-slot scheduling tuning**.

---

## Acknowledgements

- Special thanks to **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)** — this project was directly inspired by and built referencing `pico-dgx-ds4`'s pure-CUDA, zero-framework philosophy and engineering design, adapted and deeply optimized for NVIDIA DRIVE Thor (`sm_110a`) and Qwen4-35B-A3B.
- Thanks to [`RadixArk`](https://huggingface.co/RadixArk) for releasing `Qwen4-35B-A3B-NVFP4` and `Qwen4-35B-A3B-Dflash2`, and to [`OpenUncensored`](https://huggingface.co/OpenUncensored) for the optional orthogonal abliteration LoRA.

---

## License

[MIT](LICENSE)
