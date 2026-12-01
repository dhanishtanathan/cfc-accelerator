#!/usr/bin/env bash
# check_cycles.sh — is the per-timestep cycle count still a fixed constant?
#
# M4 (gate-rail elision, cfc_cell.v:249-282) skips a tanh projection's MAC
# cycles when its gate is railed. That makes the schedule DATA-DEPENDENT,
# while summarize_power_multi.py:21 and scrape_ppa.py:20 still assume a fixed
# 1811 cycles/step. If the assumption broke, sequences carrying different data
# finish at different simulated times.
#
# Each simlog records "$finish called at <ps>", so this compares that value
# across the 16 sequences of every banked design point. Identical => the fixed
# constant is still right. Spread => energy/step derived from 1811 is wrong.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
WORK="hardware/runs/gl_power/multi"

for d in "$WORK"/*/; do
    dp=$(basename "$d")
    [ -d "$d" ] || continue
    n=$(ls "$d"seq*.simlog 2>/dev/null | wc -l)
    [ "$n" -eq 0 ] && continue
    echo "== $dp ($n simlogs)"
    grep -h 'finish called at' "$d"seq*.simlog 2>/dev/null \
      | sed 's/.*finish called at //; s/ .*//' \
      | sort | uniq -c \
      | while read -r count ps; do
            echo "    $count sequence(s) ended at ${ps} ps"
        done
done
