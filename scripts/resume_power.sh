#!/usr/bin/env bash
# resume_power.sh — safely (re)start the activity-power campaign.
#
# The campaign is resume-safe: run_gl_power_multi.sh reuses any per-sequence
# VCD whose simlog recorded "PASS GL". What it does NOT handle is a sequence
# that was interrupted mid-simulation — that leaves a truncated simlog with no
# PASS line, and the script reads it as "gate-level sim NOT bit-exact" and
# aborts the whole campaign. That abort looks exactly like a correctness
# regression and is not one. This script drops those artifacts first.
#
# Usage:
#   bash scripts/resume_power.sh              # report state and resume
#   bash scripts/resume_power.sh --status     # report state only
#
# IMPORTANT: run this in the FOREGROUND, or via an agent harness's own
# background mechanism. nohup/setsid/disown inside a foreground command get
# killed when that command returns (see CLAUDE.md section 12 ops notes).
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
STATUS_ONLY=0
[ "${1:-}" = "--status" ] && STATUS_ONLY=1

live=$(pgrep -f "run_gl_power_multi.sh" | head -1)
if [ -n "$live" ]; then
  echo "campaign already running as PID $live — nothing to do"
  exit 0
fi

echo "=== per-sequence state ==="
total_done=0
for d in hardware/runs/gl_power/multi/*/; do
  [ -d "$d" ] || continue
  n=$(ls "$d"seq*.vcd.pins 2>/dev/null | wc -l)
  total_done=$((total_done + n))
  echo "  $(basename "$d"): $n/16 reusable"
done
[ "$total_done" -eq 0 ] && echo "  (no completed sequences yet)"

if [ "$STATUS_ONLY" -eq 1 ]; then
  echo "=== reports present ==="
  ls hardware/reports/power_multi_*.rpt 2>/dev/null | sed 's|.*/|  |' \
    || echo "  none"
  exit 0
fi

echo "=== dropping interrupted sequences ==="
dropped=0
for d in hardware/runs/gl_power/multi/*/; do
  [ -d "$d" ] || continue
  for s in "$d"seq*.simlog; do
    [ -e "$s" ] || continue
    if ! grep -q "PASS GL" "$s" 2>/dev/null; then
      base="${s%.simlog}"
      rm -f "$s" "$base.vcd" "$base.vcd.pins" "$base.vvp"
      echo "  dropped $(basename "$d")/$(basename "$base")"
      dropped=$((dropped + 1))
    fi
  done
  # a .vcd with no .pins means the rename step never ran
  for v in "$d"seq*.vcd; do
    [ -e "$v" ] || continue
    [ -e "$v.pins" ] || { rm -f "$v"; echo "  dropped stray $(basename "$v")"; }
  done
done
[ "$dropped" -eq 0 ] && echo "  (none to drop)"

echo "=== resuming (${NSEQ_TOTAL:-16} sequences per design point) ==="
NSEQ_TOTAL="${NSEQ_TOTAL:-16}" exec bash scripts/run_gl_power_multi.sh
