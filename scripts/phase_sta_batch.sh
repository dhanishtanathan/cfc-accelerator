#!/usr/bin/env bash
# phase_sta_batch.sh — run several OpenSTA power sessions BACK TO BACK.
#
# Strictly one at a time: phase_sta.sh refuses to start while another sta is
# live, and this driver waits for each to exit before starting the next. Two
# concurrent OpenSTA sessions are the documented way to exhaust this machine
# (CLAUDE.md 12, R5-4) and nothing here can produce that.
#
# Stops at the first failure rather than pressing on, so a memory failure on
# one point cannot cascade into a half-measured campaign. Every point is
# resume-safe, so a rerun picks up from where it stopped.
#
# Usage: bash scripts/phase_sta_batch.sh <design_point>...
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

[ $# -gt 0 ] || { echo "usage: phase_sta_batch.sh <design_point>..."; exit 1; }

echo "=== batch: $* — started $(date -Is) ==="
done_ok=()
for DP in "$@"; do
    echo
    echo "################ $DP ################"
    LOG="hardware/runs/gl_power/phase_sta_${DP}.log"
    bash scripts/phase_sta.sh "$DP" 2>&1 | tee "$LOG"
    rc=${PIPESTATUS[0]}
    if [ "$rc" -ne 0 ]; then
        echo "!! $DP FAILED (rc=$rc) — stopping the batch"
        echo "   completed before this: ${done_ok[*]:-none}"
        echo "   inspect $LOG; the campaign is resume-safe"
        exit "$rc"
    fi
    # independent confirmation that the report is actually complete: a session
    # that dies late still leaves a parseable but short report behind
    n=$(grep -c '^==== seq ' "hardware/reports/power_multi_${DP}.rpt" 2>/dev/null)
    if [ "${n:-0}" -ne 16 ]; then
        echo "!! $DP report has ${n:-0}/16 sequence sections — stopping"
        exit 1
    fi
    done_ok+=("$DP")
    echo "   $DP OK (16/16 sections)"
done

echo
echo "=== batch complete: ${done_ok[*]} — $(date -Is) ==="
