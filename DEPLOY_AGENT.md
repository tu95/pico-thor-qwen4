# pico-thor-qwen4 — Autonomous Agent Deployment Playbook (NVIDIA DRIVE Thor)

> This document is designed to be fetched and executed directly by a Coding Agent (**Claude Code / Codex / OpenClaw / Cursor**) running on an **NVIDIA DRIVE Thor** (`sm_110a`, 64 GiB unified memory) machine. Execute every step in order, verify every check, and report final health, memory headroom, and benchmark numbers to the user.

---

## 0. Choose Deployment Tier

Unless the user specifies otherwise, default to **`4×262K` (Recommended Default)**.

| Tier | `PICO_MAX_SLOTS` | `PICO_MAX_CONTEXT` | `PICO_HUGEPAGES` (`2 MiB`/page) | GPU Carveout | `PICO_PLE_CACHE_MB` | Expected GPU Free | Expected Host `MemAvailable` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lightweight (Single User) | `1` | `262144` | `16384` | `32.00 GiB` | `2048` | `~8.2 GiB` | `~23 GiB` |
| **Recommended Default** | **`4`** | **`262144`** | **`21760`** | **`42.50 GiB`** | **`2048`** | **`~7.8 GiB`** | **`~13.0 GiB`** |
| Max Concurrency (`2.1M` ctx) | `8` | `262144` | `24576` | `48.00 GiB` | `1024` | `2.81 GiB` | `~6.1 GiB` |

---

## 1. Preflight Environment Check

Run and verify:

```bash
uname -a
nvidia-smi || ls -l /dev/nvmap
which nvcc g++ python3 git
nvcc --version
free -h
df -h .
```

Requirements:
- **GPU / Arch**: NVIDIA DRIVE Thor (`sm_110a`), CUDA 12.8+ / 13.x (`nvcc` supporting `arch=compute_110a,code=sm_110a`).
- **Compiler**: `g++` supporting C++20 + OpenMP.
- **Python**: Python 3.10+ (only `tiktoken` is needed; do **NOT** install PyTorch or `transformers`).
- **Disk**: At least **28 GB** free for Hugging Face Safetensors weights (`~23 GB` target + `~1.3 GB` DFlash2).
- If `nvcc`, `g++`, or `python3` live in custom directories on this Thor host, record `PICO_EXTRA_PATH`, `PICO_EXTRA_LD_LIBRARY_PATH`, and `PICO_PYTHON` to pass to `install_service.sh` in Step 6.

---

## 2. Clone Repository & Install Minimal Python Dependency

```bash
git clone https://github.com/tu95/pico-thor-qwen4.git
cd pico-thor-qwen4
pip install -r requirements.txt
```

*(If already cloned, run `git pull --ff-only origin main` inside the repo directory.)*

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
# Default 4x262K tier (use 24576 for 8x262K, or 16384 for 1x262K)
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh

# Verify
cat /proc/sys/vm/nr_hugepages
free -h
```

Confirm `nr_hugepages` matches your chosen tier (`21760` or `24576` or `16384`) and host `MemAvailable` is healthy.

---

## 5. Build & Run Lossless Verification

Keep **100% lossless defaults** (bit-exact BF16 sparse indexer + FP8 DFlash2 with shared FP8 `lm_head`; do **NOT** pass any lossy overrides):

```bash
make -j$(nproc)

# 1) 58 sm_110a kernel unit tests (no weights required)
./build/pico-qwen4 --test-kernels

# 2) Verify 100% bit-exact greedy parity (DFlash2 ON vs OFF)
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-parity --max-tokens 128
```

Verify BOTH checks print `PASS` (`58/58` kernel tests and `100% BIT-EXACT` parity) with zero warnings or errors.

---

## 6. Install & Start Production `systemd` Service

### Option A — Default `4×262K` Tier (`42.50 GiB` GPU, `~13 GiB` host RAM free)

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

### Option B — Max-Concurrency `8×262K` Tier (`48.00 GiB` GPU, `~6.1 GiB` host RAM free)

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
- If CUDA/toolchain/Python live in non-standard paths, also pass `PICO_EXTRA_PATH`, `PICO_EXTRA_LD_LIBRARY_PATH`, and `PICO_PYTHON`.
- `install_service.sh` installs a dual-process supervisor (`wait -n`), `ExecStartPre` HugePages guard, and a `64 MiB` journald cap.

---

## 7. Final End-to-End Verification & Report

Wait ~20 seconds for safetensors loading, then verify:

```bash
# 1) Service & GPU/RAM footprint
systemctl status qwen4.service --no-pager
journalctl -u qwen4.service -n 20 --no-pager
free -h

# 2) HTTP health + OpenAI & Anthropic API smoke checks
curl -sf http://127.0.0.1:8000/health && echo ""
curl -sf http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with OK"}],"max_tokens":16,"temperature":0}' && echo ""

# 3) Standardized speed verification
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
```

Confirm:
1. `qwen4.service` is `active (running)` with `Loading DFlash2 drafter (FP8, shadow_lm_head=shared)` and `Engine ready`.
2. `dmesg` shows zero `nvmap` / OOM errors.
3. Report to the user: endpoint URL (`http://<thor-ip>:8000/v1`), active tier (`4×262K` or `8×262K`), GPU/RAM headroom, and measured `code_1x` / `code_4x` / `prefill_24k` speeds.
