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

PYTHON_BIN="${PICO_PYTHON:-python3}"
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
SOCK="${PICO_SOCK:-/tmp/pico-qwen4.sock}"
EXTRA_ARGS="${PICO_EXTRA_ARGS:-}"

rm -f "$SOCK"

ENGINE_PID=""
HTTP_PID=""
cleanup() {
    if [[ -n "$HTTP_PID" ]] && kill -0 "$HTTP_PID" 2>/dev/null; then
        kill "$HTTP_PID" 2>/dev/null || true
        wait "$HTTP_PID" 2>/dev/null || true
    fi
    if [[ -n "$ENGINE_PID" ]] && kill -0 "$ENGINE_PID" 2>/dev/null; then
        kill "$ENGINE_PID" 2>/dev/null || true
        wait "$ENGINE_PID" 2>/dev/null || true
    fi
    rm -f "$SOCK"
}
trap cleanup EXIT INT TERM

OPT_ARGS=()
if [[ -n "$DFLASH2_DIR" ]]; then
    OPT_ARGS+=(--dflash2 "$DFLASH2_DIR")
fi
if [[ -n "$LORA_DIR" ]]; then
    OPT_ARGS+=(--lora "$LORA_DIR")
fi

"$ROOT_DIR/build/pico-qwen4" \
    --model "$MODEL_DIR" \
    ${OPT_ARGS[@]+"${OPT_ARGS[@]}"} \
    --dense-dtype "$DENSE_DTYPE" \
    --kv-dtype "$KV_DTYPE" \
    --max-slots "$MAX_SLOTS" \
    --max-context "$MAX_CONTEXT" \
    --serve-sock "$SOCK" \
    $EXTRA_ARGS &
ENGINE_PID=$!

# Wait up to 90s for IPC socket to come up
for _ in $(seq 1 180); do
    if ! kill -0 "$ENGINE_PID" 2>/dev/null; then
        echo "[serve-qwen4] pico-qwen4 exited unexpectedly!" >&2
        exit 1
    fi
    if [[ -S "$SOCK" ]]; then
        break
    fi
    sleep 0.5
done

if [[ ! -S "$SOCK" ]]; then
    echo "[serve-qwen4] Timed out waiting for $SOCK" >&2
    exit 1
fi

PYTHONPATH="$ROOT_DIR/py-deps${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" "$ROOT_DIR/server.py" \
    --model "$MODEL_DIR" \
    --alias "$ALIAS" \
    --sock "$SOCK" \
    --host "$HOST" \
    --port "$PORT" \
    --max-context "$MAX_CONTEXT" \
    --max-slots "$MAX_SLOTS" &
HTTP_PID=$!

# Supervise BOTH engine & HTTP server: if either exits unexpectedly, terminate both & exit non-zero for systemd restart!
set +e
wait -n "$ENGINE_PID" "$HTTP_PID"
RC=$?
set -e
echo "[serve-qwen4] Child process exited (rc=$RC), shutting down supervisor..." >&2
exit "${RC:-1}"
