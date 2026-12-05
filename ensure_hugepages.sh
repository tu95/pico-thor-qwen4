#!/usr/bin/env bash
# Pre-start boot guard for qwen4.service (runs as root via ExecStartPre=+)
# Ensures Thor GPU HugePages carveout stays at PICO_HUGEPAGES x 2 MiB (default 21760 = 42.50 GiB):
# fits the full 4x262,144 FP8 KV/prefix-cache pool while keeping ample host RAM above nvmap.
set -euo pipefail

TARGET="${PICO_HUGEPAGES:-21760}"
HP_FILE="/proc/sys/vm/nr_hugepages"

if [[ -r "$HP_FILE" ]]; then
    CUR="$(cat "$HP_FILE")"
    if [[ "$CUR" -ne "$TARGET" ]]; then
        echo "[pico-qwen4-guard] vm.nr_hugepages=$CUR != $TARGET, adjusting..."
        echo "$TARGET" > "$HP_FILE"
        CUR="$(cat "$HP_FILE")"
        if [[ "$CUR" -lt "$TARGET" ]]; then
            sync
            echo 3 > /proc/sys/vm/drop_caches
            echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
            echo "$TARGET" > "$HP_FILE"
            CUR="$(cat "$HP_FILE")"
        fi
        echo "[pico-qwen4-guard] vm.nr_hugepages now $CUR (target $TARGET)"
    fi
fi

# Keep volatile /run/log/journal bounded on embedded rootfs
if [[ -d /run/log/journal ]]; then
    read -r JKB _ < <(du -sk /run/log/journal 2>/dev/null || echo "0")
    if [[ -n "${JKB:-}" && "$JKB" -gt 81920 ]]; then
        echo "[pico-qwen4-guard] /run/log/journal=${JKB}KiB > 80MiB, vacuuming to 64M"
        journalctl --vacuum-size=64M >/dev/null 2>&1 || true
    fi
fi
