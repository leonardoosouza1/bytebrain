#!/bin/bash
# Stability + thermal check after a voltage change (user 2026-11-05: -50 mV, target junction <= 90 C).
# Runs a sustained fp16 matmul load (<= 60% VRAM) for $1 seconds (default 900), logging every 2 s:
# edge/junction/mem temps, power, fan pwm, sclk, mclk. Fails if the kernel logs a GPU ring timeout/reset
# or the load process dies. No root needed. Log goes to /media/llm-data (storage policy).
set -uo pipefail
DUR=${1:-900}
OUT=/media/llm-data/universe-runs/gpu-tune/stress-$(date +%Y%m%d-%H%M).log
mkdir -p "$(dirname "$OUT")"
D=/sys/class/drm/card1/device
H=$(ls -d $D/hwmon/hwmon*)
PY=/home/leonardo/projects/LLM/.venv-rocm/bin/python
SINCE=$(date '+%F %T')

echo "offset: $(grep -A1 VDDGFX $D/pp_od_clk_voltage | tail -1)  sclk max: $(grep -A2 OD_SCLK $D/pp_od_clk_voltage | tail -1)" | tee "$OUT"
HSA_OVERRIDE_GFX_VERSION=10.3.0 nice -n 5 "$PY" -I -c "
import torch, time
torch.cuda.set_per_process_memory_fraction(0.6)
a = torch.randn(8192, 8192, device='cuda', dtype=torch.float16)
b = torch.randn(8192, 8192, device='cuda', dtype=torch.float16)
ref = (a @ b).float().sum().item()
end = time.time() + $DUR; n = 0; bad = 0
while time.time() < end:
    for _ in range(20): c = a @ b
    torch.cuda.synchronize(); n += 20
    if n % 400 == 0:
        s = c.float().sum().item()
        if abs(s - ref) > 1e-3 * max(1.0, abs(ref)): bad += 1
print(f'matmuls={n} mismatches={bad}')
" > "$OUT.load" 2>&1 &
LOAD=$!

MAXJ=0
while kill -0 $LOAD 2>/dev/null; do
  j=$(( $(cat $H/temp2_input) / 1000 ))
  (( j > MAXJ )) && MAXJ=$j
  echo "$(date +%T) edge=$(( $(cat $H/temp1_input)/1000 )) junction=$j mem=$(( $(cat $H/temp3_input)/1000 )) W=$(( $(cat $H/power1_average)/1000000 )) pwm=$(cat $H/pwm1) sclk=$(grep '\*' $D/pp_dpm_sclk | awk '{print $2}') mclk=$(grep '\*' $D/pp_dpm_mclk | awk '{print $2}')" >> "$OUT"
  sleep 2
done
wait $LOAD; RC=$?
HANGS=$(journalctl -k --since "$SINCE" --no-pager 2>/dev/null | grep -ciE 'ring .* timeout|gpu reset|amdgpu.*hang')
LAST=$(tail -n +2 "$OUT" | tail -n $(( DUR / 4 )))
echo "--- load rc=$RC $(cat "$OUT.load" | tail -1)  kernel_hangs=$HANGS  max_junction=$MAXJ" | tee -a "$OUT"
echo "second half avg: $(echo "$LAST" | sed -E 's/.*junction=([0-9]+).*W=([0-9]+).*/\1 \2/' | awk '{j+=$1; w+=$2; n++} END {printf "junction=%.1f C power=%.1f W (n=%d)", j/n, w/n, n}')" | tee -a "$OUT"
echo "log: $OUT"
