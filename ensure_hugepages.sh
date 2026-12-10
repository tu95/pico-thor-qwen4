#!/usr/bin/env bash
# Pre-start boot guard for qwen4.service (runs as root via ExecStartPre=+)
#   1) Ensures Thor GPU HugePages carveout stays at PICO_HUGEPAGES x 2 MiB (default 21760 = 42.50 GiB)
#   2) Keeps volatile /run/log/journal bounded on embedded rootfs
#   3) Masks embedded-OS storage quota auto-cleaner units (*partition*manager*.service) that can
#      automatically purge non-whitelisted directories (such as model weights) above 50% disk usage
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

# Guard against embedded-OS partition-quota auto-cleaner daemons that delete unrecognised
# directories on data partitions once usage crosses ~50%. Set PICO_SKIP_PARTITION_GUARD=1 to skip.
if [[ "${PICO_SKIP_PARTITION_GUARD:-0}" != "1" ]] && command -v systemctl >/dev/null 2>&1; then
    while IFS= read -r _unit; do
        [[ -z "$_unit" ]] && continue
        _state="$(systemctl is-enabled "$_unit" 2>/dev/null || true)"
        _active="$(systemctl is-active "$_unit" 2>/dev/null || true)"
        if [[ "$_state" != "masked" || "$_active" == "active" || "$_active" == "activating" ]]; then
            echo "[pico-qwen4-guard] Stopping & masking storage quota auto-cleaner '$_unit' to protect model weights"
            systemctl stop "$_unit" 2>/dev/null || true
            systemctl mask "$_unit" 2>/dev/null || true
        fi
    done < <(systemctl list-unit-files --no-legend --no-pager '*partition*manager*.service' 2>/dev/null | awk '{print $1}')
fi
