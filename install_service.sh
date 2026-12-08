#!/usr/bin/env bash
set -euo pipefail

# Idempotent systemd installer for NVIDIA DRIVE Thor:
#   1) Caps volatile journald RAM to 64 MiB
#   2) Configures vm.nr_hugepages guard (default 21760 x 2 MiB = 42.50 GiB GPU carveout)
#   3) Installs & starts qwen4.service (pico-thor-qwen4 on 0.0.0.0:8000)

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
RUN_USER="${PICO_USER:-$(id -un)}"
RUN_GROUP="${PICO_GROUP:-$(id -gn)}"
PYTHON_BIN="${PICO_PYTHON:-$(command -v python3)}"
MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-NVFP4}"
DFLASH2_DIR="${PICO_DFLASH2_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-Dflash2}"
LORA_DIR="${PICO_LORA_DIR:-}"
DENSE_DTYPE="${PICO_DENSE_DTYPE:-fp8}"
KV_DTYPE="${PICO_KV_DTYPE:-fp8}"
MAX_SLOTS="${PICO_MAX_SLOTS:-4}"
MAX_CONTEXT="${PICO_MAX_CONTEXT:-262144}"
ALIAS="${PICO_ALIAS:-qwen4-35b-a3b}"
PORT="${PICO_PORT:-8000}"
HUGEPAGES="${PICO_HUGEPAGES:-21760}"

chmod +x "$ROOT_DIR/serve-qwen4.sh" "$ROOT_DIR/ensure_hugepages.sh"

if [[ ! -x "$ROOT_DIR/build/pico-qwen4" ]]; then
    echo "[install_service] ERROR: ${ROOT_DIR}/build/pico-qwen4 not found." >&2
    echo "[install_service] Run './scripts/setup_cuda13_thor.sh' (prebuilt + CUDA 13 runtime) or 'make -j\$(nproc)' first." >&2
    exit 1
fi

sudo mkdir -p /etc/systemd/journald.conf.d
sudo tee /etc/systemd/journald.conf.d/99-ram-cap.conf >/dev/null <<'EOF'
[Journal]
Storage=volatile
RuntimeMaxUse=64M
RuntimeKeepFree=2G
EOF
sudo systemctl restart systemd-journald

ENV_LINES=(
    "Environment=PICO_PYTHON=${PYTHON_BIN}"
    "Environment=PICO_MODEL_DIR=${MODEL_DIR}"
    "Environment=PICO_DENSE_DTYPE=${DENSE_DTYPE}"
    "Environment=PICO_KV_DTYPE=${KV_DTYPE}"
    "Environment=PICO_MAX_SLOTS=${MAX_SLOTS}"
    "Environment=PICO_MAX_CONTEXT=${MAX_CONTEXT}"
    "Environment=PICO_ALIAS=${ALIAS}"
    "Environment=PICO_PORT=${PORT}"
    "Environment=PICO_HUGEPAGES=${HUGEPAGES}"
)
if [[ -n "$DFLASH2_DIR" && -d "$DFLASH2_DIR" ]]; then
    ENV_LINES+=("Environment=PICO_DFLASH2_DIR=${DFLASH2_DIR}")
fi
if [[ -n "$LORA_DIR" && -e "$LORA_DIR" ]]; then
    ENV_LINES+=("Environment=PICO_LORA_DIR=${LORA_DIR}")
fi
if [[ -n "${PICO_EXTRA_PATH:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_PATH=${PICO_EXTRA_PATH}")
fi
if [[ -n "${PICO_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_LD_LIBRARY_PATH=${PICO_EXTRA_LD_LIBRARY_PATH}")
fi
if [[ -n "${PICO_PLE_CACHE_MB:-}" ]]; then
    ENV_LINES+=("Environment=PICO_PLE_CACHE_MB=${PICO_PLE_CACHE_MB}")
fi
if [[ -n "${PICO_EXTRA_ARGS:-}" ]]; then
    ENV_LINES+=("Environment=PICO_EXTRA_ARGS=${PICO_EXTRA_ARGS}")
fi

{
    cat <<EOF
[Unit]
Description=pico-thor-qwen4 (Qwen4-35B-A3B-NVFP4 + DFlash2 direct safetensors on Thor sm_110a)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_GROUP}
WorkingDirectory=${ROOT_DIR}
EOF
    printf '%s\n' "${ENV_LINES[@]}"
    cat <<EOF
ExecStartPre=+${ROOT_DIR}/ensure_hugepages.sh
ExecStart=${ROOT_DIR}/serve-qwen4.sh
Restart=always
RestartSec=2
TimeoutStopSec=15
LimitNOFILE=65535
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF
} | sudo tee /etc/systemd/system/qwen4.service >/dev/null

sudo systemctl daemon-reload
sudo systemctl enable qwen4.service
sudo systemctl restart qwen4.service

echo "[install_service] qwen4.service started; waiting for http://127.0.0.1:${PORT}/health ..."
for _ in $(seq 1 90); do
    if out=$("$PYTHON_BIN" -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=2).read().decode())" 2>/dev/null); then
        echo "$out"
        exit 0
    fi
    sleep 1
done

echo "[install_service] Timed out waiting for /health!" >&2
sudo journalctl -u qwen4.service -n 50 --no-pager >&2
exit 1
