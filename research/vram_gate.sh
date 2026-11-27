#!/bin/bash
# Usage: vram_gate.sh <need_GB> <cmd...>
# Waits (polling 30 s) until current VRAM used + need <= 80% of total, then runs cmd. A short flock serializes the
# check+load start so two agents do not pass the gate at the same moment (each holds it for 90 s after launch).
need=$1; shift
LOCK=/media/llm-data/universe-runs/iara-lab/vram-gate.lock
while true; do
  exec 9>"$LOCK"; flock 9
  used=$(cat /sys/class/drm/card1/device/mem_info_vram_used); tot=$(cat /sys/class/drm/card1/device/mem_info_vram_total)
  if python3 -c "import sys; sys.exit(0 if $used + $need*2**30 <= 0.8*$tot else 1)"; then
    "$@" & pid=$!; sleep 90; flock -u 9; wait $pid; exit $?
  fi
  flock -u 9; echo "vram_gate: used $((used/2**20)) MiB + ${need} GB > 80%, waiting" >&2; sleep 30
done
