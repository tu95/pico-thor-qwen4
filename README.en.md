![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <a href="README.md">简体中文</a> ·
  <b>English</b> ·
  <a href="DEPLOY_AGENT.md">Autonomous Agent Deploy Playbook</a> ·
  <a href="https://github.com/tu95/pico-thor-qwen4/releases">Releases</a>
</p>

# pico-thor-qwen4

A scratch-built pure CUDA C++20 / PTX single-binary inference engine and production HTTP server for **NVIDIA DRIVE Thor** (Blackwell `sm_110a`). **Zero PyTorch, zero Python runtime dependencies** — loads raw Hugging Face Safetensors directly to run **`Qwen4-35B-A3B-NVFP4` + `DFlash2 + Pairwise-DDTree` + native BF16 27L Vision Encoder**.

Strictly enforces **zero precision loss beyond NVFP4** (exact BF16 sparse indexer, FP32 accumulation, 100% bit-exact greedy parity), with built-in OpenAI / Anthropic / SGLang APIs, live GPU dashboard, and an in-browser benchmark suite.

| Cold Prefill (`24K → 256K`) | Solo / 6-Slot Decode | Multi-Agent Mixed Concurrency (`v0.8.0`) | Pure C++20 Single Binary |
| :---: | :---: | :---: | :---: |
| **`8,966 → 8,133 tok/s`**<br>256K in `32.16s` · 10/10 needles | **`176.2 tok/s`** solo code<br>**`296.3 tok/s`** 6-agent agg | 4×Tool+2×Dec **`2.42×`** · TTFT **`2.97×`**<br>6× Dec max ITL **`-69.4%`** · 10-sess **`11.8×`** | **Zero Python · Zero IPC**<br>Anti-Loop Guardrails + Web UI |

---

## Built-in GPU Console & One-Click Benchmark

Open `http://<thor-ip>:8000/` directly in your browser (served on the same port as the API, zero extra processes, EN/ZH switcher, full responsive layout):

![pico-thor-qwen4 Web Dashboard](assets/ui-dashboard-en.png)

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui-benchmark.png" alt="Built-in Benchmark Tab" />
      <p align="center"><b>Built-in Benchmark (shortcut <code>B</code>)</b>: Run Decode concurrency sweeps (<code>×1</code>–<code>×16</code>) and cold Prefill sweeps (<code>4K</code>–<code>256K</code>) right in the browser</p>
    </td>
    <td width="50%">
      <img src="assets/ui-monitor.png" alt="Request Monitor (/api-monitor)" />
      <p align="center"><b>Request Inspector (<code>/api-monitor</code>)</b>: Inspect live prompts, reasoning traces, tool calls, answers, and per-request latency</p>
    </td>
  </tr>
</table>

- **Live Dashboard (`/`)**: Real-time Decode/Prefill tok/s with 60s sparklines, unified GPU memory breakdown (weights / KV / workspace / free), all-slot KV usage & prefix hit rate, and live logs.
- **One-Click Benchmark (`B`)**: 16 distinct coding tasks to prevent cache cheating, reporting aggregate & per-stream tok/s, TTFT, and DFlash2 acceptance length (AL).
- **Zero-Dependency APIs**: OpenAI (Chat / Completions / Responses), Anthropic (Messages / `count_tokens`), SGLang ops endpoints, and Prometheus `/metrics`.

---

## Quick Start

### One-Sentence Autonomous Agent Deploy

Paste this into **Claude Code / Codex / OpenClaw / Cursor** on any NVIDIA DRIVE Thor (including stock CUDA 12.x units) to automatically follow [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md):

```text
Follow https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md strictly to deploy and verify pico-thor-qwen4 on this NVIDIA DRIVE Thor: install the self-contained user-space CUDA 13 + cuBLAS 13.11 runtime (no OS flash, zero Python runtime deps), configure the 4×262K sweet-spot tier by default (or 6×262K / 8×262K if I specify), verify http://<host>:8000/ and /api-monitor, and report the endpoints and measured speeds.
```

### Manual 3-Step Setup

```bash
# 1. Clone + install self-contained CUDA 13.2 compat / cuBLAS 13.11 runtime + prebuilt v0.8.0 binary (zero compile)
git clone https://github.com/tu95/pico-thor-qwen4.git && cd pico-thor-qwen4
./scripts/setup_cuda13_thor.sh
# (Optional: pass --with-toolkit && make -j$(nproc) to rebuild from source)

# 2. Download raw HF Safetensors weights (zero conversion)
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4  --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 3. Verify lossless kernels + configure HugePages + install systemd service (default 4×262K sweet spot)
./build/pico-qwen4 --test-kernels
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 ./install_service.sh
```

> **Optional L2 GPU-RAM Prefix Cache (OFF by default, zero disk wear, zero host RAM cost)**: Under `6×262K` multi-agent churn, opt in via `--kv-ram-cache-gb 3.0` (`PICO_KV_RAM_CACHE_GB=3.0`) using spare GPU carveout only. Uses a fixed 16 MiB GPU block pool (0% fragmentation, 0 disk writes), boosting 10-session/6-slot Round-2 hit rate from `0% → 96.4%` and cutting TTFT from `2,859ms → 242.9ms` (**`11.8×`**).

```bash
# OpenAI API or Claude Code directly
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a C++20 LRU cache."}],"max_tokens":512,"stream":true}'

export ANTHROPIC_BASE_URL="http://127.0.0.1:8000" ANTHROPIC_API_KEY="local-thor" ANTHROPIC_MODEL="qwen4-35b-a3b"
claude
```

---

## `v0.8.0` Benchmarks (NVIDIA DRIVE Thor · `6 × 262K` · 100% Lossless)

![pico-thor-qwen4 benchmark overview](assets/benchmarks-en.png)

### 1. `v0.8.0` Single-Thor Multi-Agent Mixed Concurrency & Anti-Loop Guardrails (`6×262K`)

Built for concurrent tool-calling agents and heavy multi-session churn on a single Thor with **zero precision loss beyond NVFP4**, `v0.8.0` introduces **unified varlen packed Prefill+Decode**, a **persistent 12-thread PLE I/O pool with DFlash2 root-PLE overlap**, **`MT=1` NVFP4 MoE up to `T≤64` + calibrated DDTree EMA cutoffs**, **`-720 MiB` pinned host PLE RAM reduction + `2+2` ChatML sticky checkpoints**, **cost-decayed 6-slot eviction**, and **hardened anti-loop guardrails** (safe `DRY=0/presence=0` defaults that never corrupt IPs/flags, `</think>` boundary reset, low-diversity loop detection, and `reasoning_effort` budgets):

| Multi-Agent Concurrency Workload (Live Thor `6×262K`) | `v0.7.0` Baseline | `v0.8.0` | Gain |
| --- | ---: | ---: | ---: |
| **`W2` Mixed Burst (4× tool return + 2× active decode) wall** | `4.074 s` | **`1.684 s`** | **`2.42×`** |
| ├─ Mean 4× tool TTFT / active decode speed | `2,225.5 ms` / `36.6 tok/s` | **`750.0 ms`** / **`55.8 tok/s`** | **`2.97×`** / **`+52.5%`** |
| └─ Active decode P99 ITL / Max ITL (anti-stall) | `727.3` / `787.4 ms` | **`197.8`** / **`403.7 ms`** | **`-72.8%`** / **`-48.7%`** |
| **`W1` 6-Slot Concurrent Decode** (aggregate / max ITL) | `192.3 tok/s` · `540.2 ms` | **`222.4 tok/s`** · **`165.2 ms`** | **`+15.7%`** · **`-69.4%`** |
| **`W3` Heavy Mixed (4× decode + 2×12K cold prefill)** | P99 `533.5` / Max `638.2 ms` | **P99 `313.5` / Max `339.1 ms`** | **`-41.2%`** / **`-46.9%`** |
| **`W4` 4-Way Cold Prefill Burst (4×1.6K)** | `4,795 tok/s` (`1.358 s`) | **`6,648–6,835 tok/s`** (step **`8,008`**) | **`+42.5%`** |
| **`W5` 6-Agent × 4-Turn Multi-Turn** | — | **`10.595 s`** · **`89.2%`** hit (`99.7%` max) | TTFT `633.8 ms` |
| **`W6` 10 Heavy Sessions / 6 Slots** (`--kv-ram-cache-gb 3.0`, 0 OS RAM) | `17.449 s` · `0%` · TTFT `2,859 ms` | **`9.775 s` · `96.4%` · TTFT `242.9 ms`** | **`1.79×`** · **`11.8×` TTFT** |

### 2. Core Decode, Concurrency, `2 × 146K` & Multimodal Vision

| Workload (`6×262K` + FP8 DFlash2 + DDTree + 26L LoRA + 27L BF16 ViT) | No-Think (`t=0`) | Thinking (`t=0`) | Production (`temp=1.0`) |
| --- | ---: | ---: | ---: |
| **Solo Code / Prose / JSON** | **`175.9`** / **`88.2`** / **`207.5`** `tok/s` | **`176.2`** / **`98.6`** / **`167.2`** `tok/s` | **`165.8`** / **`93.7`** / **`210.1`** `tok/s` |
| **2× / 4× / 6× Concurrent Code Aggregate** | **`246.5`** / **`280.6`** / **`286.5`** `tok/s` | — / **`217.3`** / **`238.9`** `tok/s` | 4× `212.4` / JSON `311.1` `tok/s` |
| **4 / 6 Multi-Turn Pi Agents** (`26K` ctx + 6 tools, `99.76%` hit) | **`282.3`** (`69.9`/slot) / **`296.3`** (`49.1`/slot) | TTFT `0.33s / 0.42s` | `100%` tool-call accuracy |
| **`2 × 146K` Concurrent Decode (Code / Essay)** | **`203.3 agg`** (`87.8 + 115.5`) / **`106.1 agg`** | Cold load **`8,505 tok/s` (`17.2s`)** | Over 200+ tok/s at 2×146K |
| **Native Vision (`banner.png` / `benchmarks.png`)** | TTFT **`2.69s`** / **`12.66s`** | Decode **`200.9`** / **`153.5 tok/s`** | BF16 27L ViT (`852 MiB`) |

### 3. Full-Context Cold Prefill (`24K → 256K`) & Long-Context Decode (10/10 Needles)

| Context | Prompt | Cold Prefill (No-Think / Think) | Cold TTFT | Long-Ctx Decode (No-Think / Think) | Needles |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`24K`** | `23,524 tok` | **`8,966.1`** / **`8,899.8 tok/s`** | **`2.62 s`** | **`87.6`** / **`107.9 tok/s`** | 2/2 PASS |
| **`34K`** | `34,037 tok` | **`8,865.1`** / **`8,760.3 tok/s`** | **`3.84 s`** | **`94.1`** / **`102.5 tok/s`** | 2/2 PASS |
| **`136K`** | `138,865 tok` | **`8,488.1`** / **`8,408.6 tok/s`** | **`16.36 s`** | **`96.7`** / **`99.5 tok/s`** | 2/2 PASS |
| **`205K`** | `208,799 tok` | **`8,297.2`** / **`8,183.5 tok/s`** | **`25.17 s`** | **`104.0`** / **`92.6 tok/s`** | 2/2 PASS |
| **`256K`** | `260,191 tok` | **`8,089.4`** / **`8,003.2 tok/s`** | **`32.16 s`** | **`109.3`** / **`96.0 tok/s`** | 2/2 PASS |

*20.9K multi-turn prefix cache TTFT: **`2.430s → 0.086s` (`28.2×`)**.*

### 4. Quality & Zero-Loss Verification

| Check | Verified Result |
| --- | --- |
| **OpenAI HumanEval (164)** & **GSM8K (100)** | **`93.90% Pass@1`** (`154/164`) · **`97.0% EM`** (`97/100`) |
| **Kernel & Parity Tests** (`--test-kernels` / `parity` / `batch4,8` / `mixed-agent`) | **77/77 kernels PASS** · 100% bit-exact solo, 4-way, 8-way & varlen packed (`0.000000`) |
| **Prefix & L2 RAM Cache** (`--test-prefix-cache`) | **ALL PASS** (incl. `2+2` ChatML sticky & L2-RAM `3.0 GiB` round-trip **`max_logit_diff = 0.000000`**) |
| **Anti-Loop Guardrails** (`test_antiloop` + 3,440 live agent turns) | **38/38 ASan/UBSan PASS** · `7/7` paraphrased loop kills · **`0/3,433` false positives** |
| **API & Web UI Regression** (`tests/test_sglang_api.py` + headless Chrome) | **12/12 API PASS** (incl. `/api/bench`) + 4 viewports × 5 tabs + `/api-monitor` zero errors |

---

## Technical Deep Dives (Expandable)

<details>
<summary><b>⚙️ Thor HugePages Memory Tiers (1× / 4× / 6× / 8× 262K) & Optional L2 RAM Cache</b></summary>

On DRIVE OS RT kernels (`58.68 GiB` usable unified RAM, `2 MiB` pages), reserve GPU memory via `vm.nr_hugepages` before startup:

| Tier | Slots × Context | `vm.nr_hugepages` | GPU Carveout | Checkpoints / Slot | Engine VRAM (w/ Vision) | GPU Free | `PICO_PLE_CACHE_MB` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| Single User | `1 × 262K` | `16384` | `32.0 GiB` | `2 Tip + 4 Anchor` | `~27.5 GiB` | `~4.5 GiB` | `2048` |
| **Sweet Spot (Default)** | **`4 × 262K`** | **`21760`** | **`42.5 GiB`** | `2 Tip + 4 Anchor` | `~36.9 GiB` | **`~5.6 GiB`** | `2048` |
| **Multi-Agent** | **`6 × 262K`** | **`24576`** | **`48.0 GiB`** | **`2 Tip + 2 Anchor`** | **`42.56 GiB`** (`+L2 3G`: `45.56`) | **`5.44 GiB`** (`+L2`: `2.44`) | `1024` |
| Max Concurrency | `8 × 262K` | `24576` | `48.0 GiB` | `1 Tip + 1 Anchor` | `47.41 GiB` | `0.59 GiB` | `1024` |

- **Optional L2 Compact GPU-RAM Prefix Cache**: Enable with `--kv-ram-cache-gb <N>` (`PICO_KV_RAM_CACHE_GB=<N>`, default `0`/OFF). Allocates a fixed `16 MiB` GPU block pool for evicted conversations with **zero disk writes, zero fragmentation, and bit-exact (`0.000000`) restore**.

</details>

<details>
<summary><b>📊 Hardware Roofline Efficiency & Kernel Architecture</b></summary>

Measured on **NVIDIA DRIVE Thor-U (`14 SMs @ 1.53 GHz`, `24 MiB L2`, `228 KiB SMEM/SM`, `512 TMEM cols`, `266.0 GB/s` sustained LPDDR5X read, dense TC BF16 `175.5` / FP8 `351.0` / NVFP4 `701.9 TFLOPS`)**:

| Module / Phase | Measured Latency / Speed | Roofline Efficiency | Key Techniques |
| --- | ---: | ---: | --- |
| **LM Head (FP8 `248K×2K`)** | `1.94 ms` (`262.4 GB/s`) | **`98.5%`** | 256-bit `v8` vectorized GEMV + 28-CTA parallel argmax |
| **Pure Decode `B=1 / B=4 / B=8` (CUDA Graph)** | `12.88 / 18.08 / 23.29 ms` | **`90.6% / 97.7% / ~96%`** | 0-ULP GDN `M=4` deferred writeback + single-wave HC4 + S1 MMA 336-CTA MoE |
| **Speculative Tree (`DFlash2 + Pairwise-DDTree`)** | `176.2` solo · `280.6` 4× · `296.3` 6× | Breaks BW wall | 15 µs GPU Best-First Pairwise tree + `wy8`-tree GDN/QSA verify & commit |
| **Long-Ctx Sparse Indexer (`QSA10`, 131K × `B=4`)** | 10L Score `1.78ms` + Top-512 `1.83ms` | **`1.80×`** Top-512 speedup | 256-bit `v8` + SMEM Q cache + 12-bit 2-pass SMEM-compact exact Top-512 (PDL) |
| **Prefill Wave-6 (`20K` chunks, `24K → 256K`)** | Raw engine `9,539 → 8,713 tok/s` | MoE `73%` / HC4 `79%` | Mode 9 Hybrid `cuBLAS 13.11` Grouped NVFP4 + 18 MiB L2 persistence + 20K pool |
| **Native Multimodal Vision (27L BF16 ViT)** | `851.8 MiB` VRAM, `6.6–7.1×` TC attn | 100% lossless BF16 | Pure C++ decode / EXIF / Keys bicubic resize / 3D interleaved M-RoPE |

</details>

<details>
<summary><b>📁 Repository Layout</b></summary>

```text
pico-thor-qwen4/
├── assets/                    # Banner, benchmark overview charts & live Web UI screenshots
├── DEPLOY_AGENT.md            # Autonomous Coding Agent deployment playbook
├── Makefile                   # sm_110a build (auto-detects ./cuda13/ and embeds $ORIGIN RPATH)
├── src/
│   ├── common.cuh             # Model constants, sm_110a PTX & Blackwell PDL helpers
│   ├── safetensors.{hpp,cpp}  # Direct HF safetensors loader + O_DIRECT 2-way PLE cache
│   ├── weights.{cuh,cu}       # Async weight loader, FP8/NVFP4 packing & orthogonal LoRA
│   ├── kv_l2_cache.{cuh,cu}   # Optional zero-disk-wear 16 MiB fixed-block GPU-RAM prefix cache
│   ├── engine.{cuh,cu}        # CUDA Graphs, DDTree, cross-slot prefix cache, batching & tests
│   ├── main.cu                # CLI, --profile, self-tests & --serve-http entry point
│   ├── http/                  # Native C++20 BPE tokenizer, vision prep, HTTP/SSE & /metrics
│   └── kernels/               # dense / hc4 / ple / gdn / qsa / moe_nvfp4 / dflash2 / vision
├── web/                       # Zero-build GPU dashboard, /api-monitor & built-in benchmark UI
├── scripts/                   # setup_cuda13_thor.sh & thor_bench.py
└── tests/                     # test_cpp_tokenizer.cpp & 11-test API suite test_sglang_api.py
```

</details>

---

## Roadmap

- [x] **DFlash2 + Pairwise-DDTree compact tree verification** (Issue `#3`): Enabled by default in `v0.7.0`, lossless speedups across solo and concurrent workloads.
- [x] **Evaluate [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)**: Fully implemented & benchmarked; on Thor's `266 GB/s` LPDDR5X, 2 sequential BF16 draft passes + 2× LM Head overhead (`+4.9 ms/step`, `+2.3 GiB` VRAM) leaves `DFlash2 + Pairwise-DDTree` decisively faster end-to-end.
- [ ] **Evaluate [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)**: Assess latent-space recurrent reasoning quality vs latency tradeoff.

## Acknowledgements & License

- Built on the pure-CUDA, zero-framework philosophy of [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4). Thanks to [`RadixArk`](https://huggingface.co/RadixArk) and [`OpenUncensored`](https://huggingface.co/OpenUncensored) for open weights.
- Built-in Web UI adapted from MIT-licensed [`jesdga95/basalt`](https://github.com/jesdga95/basalt) and inspired by [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash); see [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).
- License: [MIT](LICENSE)
