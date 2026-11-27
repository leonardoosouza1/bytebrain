#!/bin/bash
# Passive thermal log during real batteries (no load of its own). Every 5 s: offset, temps, power, fan, clocks.
D=/sys/class/drm/card1/device; H=$(ls -d $D/hwmon/hwmon*)
OUT=/media/llm-data/universe-runs/gpu-tune/thermal-$(date +%Y%m%d).log
while true; do
  echo "$(date +%T) vo=$(grep -A1 VDDGFX $D/pp_od_clk_voltage | tail -1) edge=$(( $(cat $H/temp1_input)/1000 )) junction=$(( $(cat $H/temp2_input)/1000 )) mem=$(( $(cat $H/temp3_input)/1000 )) W=$(( $(cat $H/power1_average)/1000000 )) pwm=$(cat $H/pwm1) sclk=$(grep '\*' $D/pp_dpm_sclk | awk '{print $2}') mclk=$(grep '\*' $D/pp_dpm_mclk | awk '{print $2}')" >> "$OUT"
  sleep 5
done
