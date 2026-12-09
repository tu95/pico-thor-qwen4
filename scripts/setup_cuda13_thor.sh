#!/usr/bin/env bash
set -euo pipefail

# Self-contained CUDA 13.2 user-mode compat + cuBLAS 13.11.0.59 + prebuilt sm_110a binary
# installer for NVIDIA DRIVE Thor (aarch64).
#
# Runs completely in user space inside <repo>/cuda13/ — zero OS / kernel / system-driver changes.
# Works even on a brand-new stock CUDA 12.x DRIVE OS Thor without nvcc, g++, or curl.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO="${PICO_GH_REPO:-tu95/pico-thor-qwen4}"
VERSION="${PICO_RELEASE_TAG:-v0.4.0}"
MIRROR="${PICO_GH_MIRROR:-}"
WITH_TOOLKIT=0
KEEP_BINARY=0
VERIFY_SHA=1
OFFLINE_DIR=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Download and install the self-contained CUDA 13.2 compat + cuBLAS 13.11.0.59 runtime
and prebuilt pico-qwen4 binary from GitHub Release into:
  ${ROOT_DIR}/cuda13/
  ${ROOT_DIR}/build/pico-qwen4

Options:
  --with-toolkit       Also install the optional offline nvcc 13.2 compiler toolkit
                       (for rebuilding from source via 'make -j\$(nproc)' on CUDA 12.x Thor)
  --version <tag>      Release tag to download (default: ${VERSION})
  --offline-dir <dir>  Install from local tarballs + SHA256SUMS.txt (no internet required)
  --keep-binary        Do not overwrite an existing build/pico-qwen4
  --no-verify          Skip SHA256 checksum verification
  -h, --help           Show this help message

Environment overrides:
  PICO_GH_REPO         GitHub repository (default: tu95/pico-thor-qwen4)
  PICO_RELEASE_TAG     Release tag (default: v0.4.0)
  PICO_GH_MIRROR       Optional URL prefix (e.g. https://gh-proxy.com/)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-toolkit) WITH_TOOLKIT=1; shift ;;
        --version)      VERSION="$2"; shift 2 ;;
        --offline-dir)  OFFLINE_DIR="$2"; shift 2 ;;
        --keep-binary)  KEEP_BINARY=1; shift ;;
        --no-verify)    VERIFY_SHA=0; shift ;;
        -h|--help)      usage; exit 0 ;;
        *)              echo "[setup_cuda13_thor] Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

ARCH="$(uname -m)"
if [[ "$ARCH" != "aarch64" ]]; then
    echo "[setup_cuda13_thor] WARNING: Expected aarch64 (NVIDIA DRIVE Thor), got '$ARCH'." >&2
fi

RUNTIME_TAR="pico-thor-cuda13-runtime-${VERSION}.tar.gz"
NVCC_TAR="pico-thor-cuda132-nvcc-${VERSION}.tar.gz"
SUMS_FILE="SHA256SUMS.txt"

BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"
if [[ -n "$MIRROR" ]]; then
    MIRROR="${MIRROR%/}/"
    BASE_URL="${MIRROR}${BASE_URL}"
fi

PYTHON_BIN="${PICO_PYTHON:-$(command -v python3 || true)}"

download_file() {
    local url="$1"
    local dst="$2"
    echo "[setup_cuda13_thor] Downloading ${url} ..."
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --retry-delay 2 --progress-bar -o "$dst" "$url"
    elif command -v wget >/dev/null 2>&1; then
        wget --tries=3 --show-progress -O "$dst" "$url"
    elif [[ -n "$PYTHON_BIN" ]]; then
        "$PYTHON_BIN" - "$url" "$dst" <<'PY'
import sys, urllib.request
url, dst = sys.argv[1], sys.argv[2]
req = urllib.request.Request(url, headers={"User-Agent": "pico-thor-qwen4-setup"})
with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as f:
    total = int(r.headers.get("Content-Length", "0") or 0)
    done = 0
    last_pct = -1
    while True:
        chunk = r.read(1024 * 1024)
        if not chunk:
            break
        f.write(chunk)
        done += len(chunk)
        if total > 0:
            pct = int(done * 100 / total)
            if pct >= last_pct + 5 or pct == 100:
                print(f"\r  {done / 1048576:.1f} / {total / 1048576:.1f} MiB ({pct}%)", end="", flush=True)
                last_pct = pct
print()
PY
    else
        echo "[setup_cuda13_thor] ERROR: Need curl, wget, or python3 to download files." >&2
        exit 1
    fi
}

verify_sha256() {
    local sums_path="$1"
    local file_path="$2"
    local file_name
    file_name="$(basename "$file_path")"
    local expected
    expected="$(awk -v f="$file_name" '$2 == f || $2 == ("*" f) { print $1; exit }' "$sums_path")"
    if [[ -z "$expected" ]]; then
        echo "[setup_cuda13_thor] ERROR: ${file_name} not found in ${sums_path}" >&2
        exit 1
    fi
    local actual=""
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$file_path" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 "$file_path" | awk '{print $1}')"
    elif [[ -n "$PYTHON_BIN" ]]; then
        actual="$("$PYTHON_BIN" -c 'import hashlib, sys; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(c) for c in iter(lambda: f.read(1048576), b"")]; print(h.hexdigest())' "$file_path")"
    else
        echo "[setup_cuda13_thor] WARNING: No sha256 tool found; skipping verification." >&2
        return 0
    fi
    if [[ "$actual" != "$expected" ]]; then
        echo "[setup_cuda13_thor] ERROR: SHA256 mismatch for ${file_name}!" >&2
        echo "  expected: ${expected}" >&2
        echo "  actual:   ${actual}" >&2
        exit 1
    fi
    echo "[setup_cuda13_thor] SHA256 OK: ${file_name}"
}

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pico-cuda13-setup.XXXXXX")"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

fetch_asset() {
    local name="$1"
    local dst="$TMP_DIR/$name"
    if [[ -n "$OFFLINE_DIR" ]]; then
        if [[ ! -f "$OFFLINE_DIR/$name" ]]; then
            echo "[setup_cuda13_thor] ERROR: Missing offline asset: $OFFLINE_DIR/$name" >&2
            exit 1
        fi
        cp -f "$OFFLINE_DIR/$name" "$dst"
    else
        download_file "${BASE_URL}/${name}" "$dst"
    fi
}

if [[ "$VERIFY_SHA" -eq 1 ]]; then
    fetch_asset "$SUMS_FILE"
fi

fetch_asset "$RUNTIME_TAR"
if [[ "$VERIFY_SHA" -eq 1 ]]; then
    verify_sha256 "$TMP_DIR/$SUMS_FILE" "$TMP_DIR/$RUNTIME_TAR"
fi

if [[ "$WITH_TOOLKIT" -eq 1 ]]; then
    fetch_asset "$NVCC_TAR"
    if [[ "$VERIFY_SHA" -eq 1 ]]; then
        verify_sha256 "$TMP_DIR/$SUMS_FILE" "$TMP_DIR/$NVCC_TAR"
    fi
fi

echo "[setup_cuda13_thor] Extracting CUDA 13 + cuBLAS 13.11 runtime into ${ROOT_DIR}/cuda13 ..."
EXTRACT_DIR="$TMP_DIR/extract"
mkdir -p "$EXTRACT_DIR"
tar -xzf "$TMP_DIR/$RUNTIME_TAR" -C "$EXTRACT_DIR"

if [[ "$WITH_TOOLKIT" -eq 1 ]]; then
    echo "[setup_cuda13_thor] Extracting optional nvcc 13.2 compiler toolkit ..."
    tar -xzf "$TMP_DIR/$NVCC_TAR" -C "$EXTRACT_DIR"
fi

rm -rf "$ROOT_DIR/cuda13"
mv "$EXTRACT_DIR/cuda13" "$ROOT_DIR/cuda13"

if [[ -f "$EXTRACT_DIR/bin/pico-qwen4" ]]; then
    mkdir -p "$ROOT_DIR/build"
    if [[ "$KEEP_BINARY" -eq 1 && -x "$ROOT_DIR/build/pico-qwen4" ]]; then
        echo "[setup_cuda13_thor] Keeping existing ${ROOT_DIR}/build/pico-qwen4 (--keep-binary)."
    else
        rm -f "$ROOT_DIR/build/pico-qwen4"
        cp -a "$EXTRACT_DIR/bin/pico-qwen4" "$ROOT_DIR/build/pico-qwen4"
        chmod +x "$ROOT_DIR/build/pico-qwen4"
        echo "[setup_cuda13_thor] Installed prebuilt binary -> ${ROOT_DIR}/build/pico-qwen4"
    fi
fi

# Generate helper env script for interactive shells
cat > "$ROOT_DIR/cuda13/env.sh" <<'EOF'
# Source this file to use the self-contained CUDA 13 + cuBLAS 13.11 runtime in an interactive shell:
#   source cuda13/env.sh
_PICO_CUDA13_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "${_PICO_CUDA13_DIR}/rt/bin" ]; then
    export PATH="${_PICO_CUDA13_DIR}/rt/bin:${PATH}"
fi
export LD_LIBRARY_PATH="${_PICO_CUDA13_DIR}/cublas/lib:${_PICO_CUDA13_DIR}/compat:${_PICO_CUDA13_DIR}/rt/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
unset _PICO_CUDA13_DIR
EOF

# Sanity checks
for req in \
    "$ROOT_DIR/cuda13/cublas/lib/libcublasLt.so.13" \
    "$ROOT_DIR/cuda13/cublas/lib/libcublas.so.13" \
    "$ROOT_DIR/cuda13/compat/libcuda.so.1.1" \
    "$ROOT_DIR/cuda13/rt/lib/libcudart.so.13"; do
    if [[ ! -f "$req" ]]; then
        echo "[setup_cuda13_thor] ERROR: Expected runtime file missing: $req" >&2
        exit 1
    fi
done

echo ""
echo "[setup_cuda13_thor] Done! Installed self-contained CUDA 13 + cuBLAS 13.11 runtime (${VERSION}):"
echo "  Runtime dir:   ${ROOT_DIR}/cuda13"
echo "  Binary:        ${ROOT_DIR}/build/pico-qwen4"
if [[ -x "$ROOT_DIR/cuda13/rt/bin/nvcc" ]]; then
    echo "  nvcc toolkit:  ${ROOT_DIR}/cuda13/rt/bin/nvcc"
fi
echo ""
echo "Next steps:"
echo "  1) Verify 63 sm_110a kernels (zero env vars required):"
echo "       ./build/pico-qwen4 --test-kernels"
if [[ -x "$ROOT_DIR/cuda13/rt/bin/nvcc" ]]; then
    echo "  2) Optional rebuild from source:"
    echo "       make -j\$(nproc)"
fi
echo "  3) serve-qwen4.sh and install_service.sh automatically detect ./cuda13/."
