#!/usr/bin/env bash
# phase_power.sh — run the activity-power campaign for ONE design point.
#
# The Stage C campaign is deliberately split one point per invocation so it is
# never a single 10-hour job. Each invocation:
#   1. refuses to start if another campaign or OpenSTA session is live
#      (OpenSTA takes 4-5 GB; two at once exhausts this machine - CLAUDE.md 12)
#   2. drops any sequence interrupted mid-simulation, which would otherwise be
#      misread as "gate-level sim NOT bit-exact" and abort the whole run
#   3. hands off to run_gl_power_multi.sh filtered to that point (resume-safe:
#      completed sequences are reused)
#
# Usage: bash scripts/phase_power.sh <design_point>
# Log:   hardware/runs/gl_power/phase_<design_point>.log
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
DP="${1:?usage: phase_power.sh <design_point>}"

live=$(pgrep -f "run_gl_power_multi.sh" | head -1)
if [ -n "$live" ]; then
  echo "REFUSING: a campaign is already running as PID $live"
  exit 1
fi
sta_live=$(pgrep -x sta | head -1)
if [ -n "$sta_live" ]; then
  echo "REFUSING: an OpenSTA session is already live as PID $sta_live"
  exit 1
fi

mdir="hardware/runs/gl_power/multi/$DP"
if [ -d "$mdir" ]; then
  echo "=== dropping interrupted sequences in $DP ==="
  dropped=0
  for s in "$mdir"/seq*.simlog; do
    [ -e "$s" ] || continue
    if ! grep -q "PASS GL" "$s" 2>/dev/null; then
      base="${s%.simlog}"
      rm -f "$s" "$base.vcd" "$base.vcd.pins" "$base.vvp"
      echo "  dropped $(basename "$base")"
      dropped=$((dropped + 1))
    fi
  done
  # a .vcd with no .pins means the net-to-pin rename step never ran
  for v in "$mdir"/seq*.vcd; do
    [ -e "$v" ] || continue
    [ -e "$v.pins" ] || { rm -f "$v"; echo "  dropped stray $(basename "$v")"; }
  done
  [ "$dropped" -eq 0 ] && echo "  (none to drop)"
fi

LOG="hardware/runs/gl_power/phase_${DP}.log"
mkdir -p "$(dirname "$LOG")"
echo "=== starting $DP at $(date -Is) — log: $LOG ==="
NSEQ_TOTAL="${NSEQ_TOTAL:-16}" bash scripts/run_gl_power_multi.sh "$DP" 2>&1 \
  | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "=== $DP finished at $(date -Is) with rc=$rc ==="
exit "$rc"
