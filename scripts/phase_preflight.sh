#!/usr/bin/env bash
# phase_preflight.sh — read-only sanity check before each power phase.
# Confirms: nothing else is running, swap is active, memory is free, the
# netlist and reference vectors for the requested point exist, and reports
# how many sequences are already banked.
#
# Usage: bash scripts/phase_preflight.sh <design_point>
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
DP="${1:?usage: phase_preflight.sh <design_point>}"

echo "=== concurrent jobs (must be empty) ==="
pgrep -a -f "run_gl_power_multi.sh|openroad|[^a-z]sta |vvp " | grep -v pgrep || echo "  none"

echo "=== memory / swap ==="
free -h | sed -n '1,3p'
swapon --show || echo "  NO SWAP ACTIVE"

echo "=== disk ==="
df -h "$ROOT" | tail -1

echo "=== netlist ==="
find "hardware/runs/$DP/ppa/final/nl" -name '*.nl.v' 2>/dev/null \
  || echo "  MISSING netlist for $DP"

echo "=== reference vectors ==="
vdir="rtl/tb/vectors/$DP"
if [ -d "$vdir" ]; then
  echo "  $vdir: $(ls "$vdir" | wc -l) files"
else
  echo "  MISSING $vdir"
fi

echo "=== banked sequences ==="
mdir="hardware/runs/gl_power/multi/$DP"
if [ -d "$mdir" ]; then
  ok=$(ls "$mdir"/seq*.vcd.pins 2>/dev/null | wc -l)
  echo "  $ok/16 reusable"
  for s in "$mdir"/seq*.simlog; do
    [ -e "$s" ] || continue
    grep -q "PASS GL" "$s" 2>/dev/null || echo "  INTERRUPTED: $(basename "$s")"
  done
else
  echo "  0/16 (no directory yet)"
fi
