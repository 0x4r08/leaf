#!/usr/bin/env bash
# Run a command inside a memory-bounded cgroup scope with a self-sacrificing
# OOM score, so a runaway build or benchmark is killed before the desktop.
set -u

if [ "$#" -eq 0 ]; then
    echo "usage: safe_run.sh <command> [args...]" >&2
    exit 2
fi

avail_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
avail_mb=$((avail_kb / 1024))

# Clamp the cgroup budget: leave 2 GiB for the rest of the system, never below
# 4 GiB unless the host itself is smaller, and never above 12 GiB.
mem_max=$((avail_mb - 2048))
if [ "$mem_max" -gt 12288 ]; then mem_max=12288; fi
if [ "$mem_max" -lt 4096 ]; then mem_max=4096; fi
hard_cap=$((avail_mb - 1024))
if [ "$hard_cap" -lt 512 ]; then hard_cap=512; fi
if [ "$mem_max" -gt "$hard_cap" ]; then mem_max=$hard_cap; fi

mem_high=$((mem_max - 1024))
if [ "$mem_high" -lt 256 ]; then mem_high=256; fi

echo "[safe_run] MemAvailable=${avail_mb}MB MemoryHigh=${mem_high}MB MemoryMax=${mem_max}MB" >&2

have_systemd=0
if command -v systemd-run >/dev/null 2>&1 && systemd-run --user --scope -q -p MemoryMax=1024M -- true >/dev/null 2>&1; then
    have_systemd=1
fi

if [ "$have_systemd" -eq 1 ]; then
    exec systemd-run --user --scope -q \
        -p MemoryHigh="${mem_high}M" \
        -p MemoryMax="${mem_max}M" \
        -p MemorySwapMax=2G \
        -- bash -c 'echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true; exec "$@"' _ "$@"
fi

# Fallback: no cgroup isolation available. Raise the OOM score and run.
if [ -w /proc/self/oom_score_adj ]; then
    echo 1000 > /proc/self/oom_score_adj 2>/dev/null || true
elif command -v choom >/dev/null 2>&1; then
    exec choom -n 1000 -- "$@"
fi
exec "$@"
