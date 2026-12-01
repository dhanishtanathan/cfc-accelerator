#!/usr/bin/env bash
# run_openlane.sh — Phase 5: run all frozen design points through OpenLane2.
# Must be launched from anywhere; enters ~/openlane2 nix-shell itself.
# Usage: scripts/run_openlane.sh [dp ...]     (default: all four)
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DPS=("$@")
[ ${#DPS[@]} -eq 0 ] && DPS=(dp4_4b_pwl dp3_8b_pwl dp2_8b_lut dp1_16b_lut)

mkdir -p "$ROOT/hardware/runs/logs"
overall=0
for dp in "${DPS[@]}"; do
  echo "=== OpenLane: $dp  ($(date +%H:%M:%S)) ==="
  log="$ROOT/hardware/runs/logs/$dp.log"
  (cd ~/openlane2 && nix-shell --run \
     "openlane --run-tag ppa --overwrite --condensed '$ROOT/hardware/configs/$dp/config.json'") \
     > "$log" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "    OK  ($(date +%H:%M:%S))"
  else
    echo "    FAILED rc=$rc — tail of $log:"
    tail -15 "$log"
    overall=1
  fi
done
exit $overall
