#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Auto-detect self-contained CUDA 13 + cuBLAS 13.11 runtime (installed via scripts/setup_cuda13_thor.sh)
if [[ -d "$ROOT_DIR/cuda13/rt/bin" ]]; then
    export PATH="$ROOT_DIR/cuda13/rt/bin:$PATH"
fi
CUDA13_LD=""
for _d in "$ROOT_DIR/cuda13/cublas/lib" "$ROOT_DIR/cuda13/compat" "$ROOT_DIR/cuda13/rt/lib"; do
    if [[ -d "$_d" ]]; then
        CUDA13_LD="${CUDA13_LD:+$CUDA13_LD:}$_d"
    fi
done
if [[ -n "$CUDA13_LD" ]]; then
    export LD_LIBRARY_PATH="${CUDA13_LD}:${LD_LIBRARY_PATH:-}"
fi

# Optional custom CUDA / toolchain paths (override above if explicitly set)
if [[ -n "${PICO_EXTRA_PATH:-}" ]]; then
    export PATH="${PICO_EXTRA_PATH}:$PATH"
fi
if [[ -n "${PICO_EXTRA_LD_LIBRARY_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${PICO_EXTRA_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"
fi

MODEL_DIR="${PICO_MODEL_DIR:-$ROOT_DIR/models/Qwen4-35B-A3B-NVFP4}"
DFLASH2_DIR="${PICO_DFLASH2_DIR:-}"
LORA_DIR="${PICO_LORA_DIR:-}"
DENSE_DTYPE="${PICO_DENSE_DTYPE:-fp8}"
KV_DTYPE="${PICO_KV_DTYPE:-fp8}"
MAX_SLOTS="${PICO_MAX_SLOTS:-4}"
MAX_CONTEXT="${PICO_MAX_CONTEXT:-262144}"
ALIAS="${PICO_ALIAS:-qwen4-35b-a3b}"
HOST="${PICO_HOST:-0.0.0.0}"
PORT="${PICO_PORT:-8000}"
WEB_DIR="${PICO_WEB_DIR:-$ROOT_DIR/web}"
API_KEY="${PICO_API_KEY:-}"
KV_RAM_CACHE_GB="${PICO_KV_RAM_CACHE_GB:-0}"
EXTRA_ARGS="${PICO_EXTRA_ARGS:-}"

OPT_ARGS=()
if [[ -n "$DFLASH2_DIR" ]]; then
    OPT_ARGS+=(--dflash2 "$DFLASH2_DIR")
fi
if [[ -n "$LORA_DIR" ]]; then
    OPT_ARGS+=(--lora "$LORA_DIR")
fi
if [[ -n "$API_KEY" ]]; then
    OPT_ARGS+=(--api-key "$API_KEY")
fi
if [[ -n "$KV_RAM_CACHE_GB" && "$KV_RAM_CACHE_GB" != "0" && "$KV_RAM_CACHE_GB" != "0.0" ]]; then
    OPT_ARGS+=(--kv-ram-cache-gb "$KV_RAM_CACHE_GB")
fi

# Single native C++20 binary: CUDA engine + HTTP/SSE API server + built-in Web UI (zero Python)
exec "$ROOT_DIR/build/pico-qwen4" \
    --model "$MODEL_DIR" \
    ${OPT_ARGS[@]+"${OPT_ARGS[@]}"} \
    --dense-dtype "$DENSE_DTYPE" \
    --kv-dtype "$KV_DTYPE" \
    --max-slots "$MAX_SLOTS" \
    --max-context "$MAX_CONTEXT" \
    --serve-http \
    --host "$HOST" \
    --port "$PORT" \
    --alias "$ALIAS" \
    --web-dir "$WEB_DIR" \
    $EXTRA_ARGS
