# pico-thor-qwen4 — Autonomous Agent Deployment Playbook (NVIDIA DRIVE Thor)

> This document is designed to be fetched and executed directly by a Coding Agent (**Claude Code / Codex / OpenClaw / Cursor**) running on an **NVIDIA DRIVE Thor** (`sm_110a`, 64 GiB unified memory) machine — including a **brand-new stock CUDA 12.x DRIVE OS Thor car unit with no CUDA 13, no `nvcc`, and no `g++`**. Execute every step in order, verify every check, and report final health, memory headroom, and benchmark numbers to the user.

---

## 0. Choose Deployment Tier

Unless the user explicitly requests `8` slots, default to **`4×262K` (Recommended Production Sweet Spot)** — it delivers high per-slot decode (`~69.6–71.5 tok/s` median, `278.7–285.5 tok/s` aggregate) while keeping generous GPU (`~5.6 GiB` at 42.5G / `11.1 GiB` at 48G) and host RAM (`~11.5+ GiB`) headroom.

| Tier | `PICO_MAX_SLOTS` | `PICO_MAX_CONTEXT` | `PICO_HUGEPAGES` (`2 MiB`/page) | GPU Carveout | `PICO_PLE_CACHE_MB` | Expected GPU Free | Expected Host `MemAvailable` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lightweight (Single User) | `1` | `262144` | `16384` | `32.00 GiB` | `2048` | `~4.5 GiB` | `~22 GiB` |
| **Recommended Sweet Spot (Default)** | **`4`** | **`262144`** | **`21760`** | **`42.50 GiB`** | **`2048`** | **`~5.6 GiB`** (`11.1 GiB` @ 48G) | **`~11.5 GiB`** |
| Multi-Agent (`6×262K`, opt. `L2=3G`) | `6` | `262144` | `24576` | `48.00 GiB` | `1024` | `~5.4 GiB` (`2.44 GiB` w/ `L2=3G`) | `~3.4 GiB` |
| Max Concurrency (`2.1M` ctx) | `8` | `262144` | `24576` | `48.00 GiB` | `1024` | `0.59 GiB` (`1.44 GiB` `--no-vision`) | `~3.0 GiB` |

---

## 1. Preflight Environment Check

Run and verify:

```bash
uname -a
ls -l /dev/nvmap
which python3 git
free -h
df -h .
```

Requirements:
- **GPU / OS**: NVIDIA DRIVE Thor (`aarch64`, Blackwell `sm_110a`, stock DRIVE OS kernel with `/dev/nvmap` and 64 GiB unified memory).
- **CUDA 13 / `nvcc` / `g++`**: **NOT required on the host!** Step 2 pulls the self-contained **CUDA 13.2 user-mode compat + `cuBLAS 13.11.0.59` + prebuilt `v0.8.0` `sm_110a` single binary** from GitHub Release `v0.8.0` completely into `./cuda13/` — zero OS flashing, zero kernel/driver changes.
- **Python**: **NOT required at runtime!** The `pico-qwen4` binary embeds a pure C++20 SGLang-parity HTTP/SSE server (OpenAI Chat / Completions / Responses, Anthropic Messages, Prometheus `/metrics`, native tokenizer & vision preprocessor) plus the built-in Web UI (`/` and `/api-monitor`).
- **Disk**: At least **30 GB** free (`~23 GB` target model + `~1.3 GB` DFlash2 + `~1.1 GB` unpacked CUDA 13 runtime).

> **CRITICAL — Embedded OS Storage Quota Guard (Run BEFORE Downloading Weights!)**
> Some embedded DRIVE OS images ship a background storage-quota cleanup service (e.g. `*partition*manager*.service`) that monitors data partitions and **automatically deletes unrecognised top-level directories** once partition usage crosses ~50% — which can silently wipe your 25–45 GB model directory right after download!
> Check and permanently mask any such partition-cleaner unit **before** downloading weights (`ensure_hugepages.sh` and `install_service.sh` also enforce this automatically):
>
> ```bash
> for u in $(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' | awk '{print $1}'); do
>   echo "Masking storage quota auto-cleaner: $u"
>   sudo systemctl stop "$u" && sudo systemctl mask "$u"
> done
> ```

---

## 2. Clone Repository & Pull Release `v0.8.0` CUDA 13 Runtime + Prebuilt Binary (Zero Python Runtime Deps)

```bash
git clone https://github.com/tu95/pico-thor-qwen4.git
cd pico-thor-qwen4

# Pull self-contained CUDA 13.2 compat + cuBLAS 13.11.0.59 + verified prebuilt v0.8.0 binary
# (automatically verifies SHA256; falls back to python3 if curl/wget are absent)
./scripts/setup_cuda13_thor.sh
```

Notes:
- If already cloned, run `git pull --ff-only origin main` before `./scripts/setup_cuda13_thor.sh`.
- **Optional build from source**: if this machine has `g++` (C++20 + OpenMP) and you want to compile from source, run `./scripts/setup_cuda13_thor.sh --with-toolkit` (pulls an extra `72 MiB` offline `nvcc 13.2` package) and then run `make -j$(nproc)`.
- **Mirror / Air-gapped car bench**: set `PICO_GH_MIRROR="https://gh-proxy.com/"` if GitHub access is slow, or pre-download the Release `v0.8.0` files (`pico-thor-cuda13-runtime-v0.8.0.tar.gz`, `SHA256SUMS.txt`) and run `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/assets`.

---

## 3. Download Raw Hugging Face Safetensors Weights (Zero Conversion)

```bash
mkdir -p models

# Target model (~23 GB NVFP4/FP8 raw HF safetensors)
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir models/Qwen4-35B-A3B-NVFP4

# DFlash2 speculative drafter (strongly recommended: ~2x solo decode, 100% bit-exact greedy parity)
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/Qwen4-35B-A3B-Dflash2
```

Optional (only if the user explicitly requests the rank-2 orthogonal abliteration LoRA, `416 KiB` VRAM):

```bash
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

*(If `huggingface-cli` is not in PATH, use `hf download` or `python3 -m huggingface_hub.commands.huggingface_cli download`; if network needs a mirror, set `HF_ENDPOINT` accordingly.)*

---

## 4. Configure Thor HugePages (Mandatory on DRIVE OS)

On NVIDIA DRIVE OS RT kernels, `nvmap_page_pool` does not shrink back to host RAM. Reserve exact GPU HugePages for your chosen tier before launching long-context slots:

```bash
# Default 4x262K sweet-spot tier (use 24576 for 8x262K, or 16384 for 1x262K)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh

# Verify
cat /proc/sys/vm/nr_hugepages
free -h
```

Confirm `nr_hugepages` matches your chosen tier (`21760`, `24576`, or `16384`) and host `MemAvailable` is healthy.

---

## 5. Lossless Verification (Zero Precision Drop Over NVFP4)

Keep **100% lossless defaults** (bit-exact BF16 sparse indexer + FP8 DFlash2 with shared FP8 `lm_head` + Mode 9 Hybrid Grouped NVFP4 + boot-time FP8 autotuning; do **NOT** pass any lossy overrides).

Thanks to the embedded `$ORIGIN/../cuda13` `RPATH`, `./build/pico-qwen4` automatically loads `./cuda13/cublas/lib` (`cuBLAS 13.11.0.59`), `./cuda13/compat` (CUDA 13.2 compat), and `./cuda13/rt/lib` (`libcudart.so.13`) with **zero `LD_LIBRARY_PATH` setup**:

```bash
# (Optional, only if you passed --with-toolkit and want to compile from source)
# make -j$(nproc)

# 1) 77 sm_110a kernel unit tests (incl. Mode 9 Grouped NVFP4, varlen packed attention, DDTree, QSA v8/2-pass, penalties & ViT; no weights required)
./build/pico-qwen4 --test-kernels

# 2) Verify 100% bit-exact greedy parity (DFlash2 ON vs OFF)
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-parity --max-tokens 128
```

Verify BOTH checks print `PASS` (**`77/77`** kernel tests including `moe_tcgen05_nvfp4 rel_l2=0, max_err=0`, and **`100% BIT-EXACT`** parity).

---

## 6. Install & Start Production `systemd` Service

`serve-qwen4.sh` automatically detects `./cuda13/` (zero extra CUDA env vars needed).

### Option A — Default `4×262K` Sweet-Spot Tier (`42.50 GiB` GPU, `~13 GiB` host RAM free)

```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=21760 \
PICO_PLE_CACHE_MB=2048 \
PICO_PORT=8000 \
./install_service.sh
```

### Option B — Max-Concurrency `8×262K` Tier (`48.00 GiB` GPU, `~5.7 GiB` host RAM free)

```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=8 \
PICO_MAX_CONTEXT=262144 \
PICO_HUGEPAGES=24576 \
PICO_PLE_CACHE_MB=1024 \
PICO_PORT=8000 \
./install_service.sh
```

Notes:
- Append `PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA"` only if optional LoRA was downloaded.
- If `python3` or custom libs live in non-standard paths, also pass `PICO_PYTHON`, `PICO_EXTRA_PATH`, or `PICO_EXTRA_LD_LIBRARY_PATH`.
- `install_service.sh` runs the single-binary `--serve-http` process directly (zero Python), installs the `ExecStartPre` HugePages + storage-quota auto-cleaner guard, and caps volatile `journald` to `64 MiB`.
- Built-in Web UI is served automatically on `http://<thor-ip>:8000/` (dashboard) and `http://<thor-ip>:8000/api-monitor` (live request inspector).

---

## 7. Final End-to-End Verification & Report

Wait ~20 seconds for safetensors loading, then verify:

```bash
# 1) Service & GPU/RAM footprint
systemctl status qwen4.service --no-pager
journalctl -u qwen4.service -n 25 --no-pager
free -h

# 2) Verify live engine loaded cuBLAS 13.11 + CUDA 13 compat from ./cuda13
ENGINE_PID=$(pgrep -x pico-qwen4 | head -n 1)
grep -E "libcublasLt|libcuda\.so|libcudart" "/proc/${ENGINE_PID}/maps" | awk '{print $6}' | sort -u

# 3) HTTP health + OpenAI smoke check (uses python3 so it works even without curl)
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5).read().decode())"
python3 -c 'import json, urllib.request
req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions",
    data=json.dumps({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":16,"temperature":0}).encode(),
    headers={"Content-Type":"application/json"})
print(urllib.request.urlopen(req, timeout=30).read().decode())'

# 4) Standardized speed verification
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
```

Confirm:
1. `qwen4.service` is `active (running)` with `Loading DFlash2 drafter (FP8, shadow_lm_head=shared)`, `Loaded Vision Encoder: 27L ViT + Merger`, and `Engine ready`.
2. `/proc/$ENGINE_PID/maps` shows `./cuda13/cublas/lib/libcublasLt.so.13` and `./cuda13/compat/libcuda.so.1.1`.
3. `dmesg` shows zero `nvmap` / OOM errors.
4. Verify the built-in live Web speed dashboard & benchmark UI returns HTTP 200 (`http://127.0.0.1:8000/` and `http://127.0.0.1:8000/api-monitor`).
5. Report to the user: API URL (`http://<thor-ip>:8000/v1`), built-in Web speed dashboard & benchmark URL (`http://<thor-ip>:8000/` and `/api-monitor`), active tier (`4×262K`, `6×262K`, or `8×262K`), GPU/RAM headroom, and measured `code_1x` / `code_4x` / `prefill_24k` speeds.
