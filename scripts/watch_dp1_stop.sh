#!/usr/bin/env bash
# watch_dp1_stop.sh — let dp1's OpenSTA session finish, then stop the batch
# BEFORE dp6 does any real work.
#
# phase_sta_batch.sh would start dp6 the instant dp1 returns, and dp6 is a
# ~3.5 h session. This watcher waits for the batch's own completion line for
# dp1 — printed only after phase_sta.sh returned AND the report was confirmed
# at 16/16 sections — then kills the batch and any dp6 session that had just
# begun. dp6 is resume-safe and its 16 VCDs stay banked, so stopping it early
# costs nothing but the seconds it had been running.
#
# Deliberately does NOT touch dp1's own sta process: it only acts once dp1 is
# already complete.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

BATCH_LOG="hardware/runs/gl_power/phase_sta_batch2.log"
RPT="hardware/reports/power_multi_dp1_16b_lut.rpt"
start=$(date +%s)

while :; do
    if grep -q "dp1_16b_lut OK (16/16 sections)" "$BATCH_LOG" 2>/dev/null; then
        echo "=== dp1_16b_lut COMPLETE at $(date -Is) ==="
        # stop the batch driver first so it cannot spawn anything further
        pkill -f phase_sta_batch.sh 2>/dev/null
        sleep 1
        # then any dp6 session that already started (seconds of work at most)
        pkill -f "run_gl_power_multi.sh dp6_16b_pwl" 2>/dev/null
        pkill -f "phase_sta.sh dp6_16b_pwl" 2>/dev/null
        pkill -x sta 2>/dev/null
        sleep 3
        pkill -9 -x sta 2>/dev/null
        echo "=== batch stopped; dp6 NOT run ==="
        echo -n "dp1 sections: "; grep -c '^==== seq ' "$RPT" 2>/dev/null
        exit 0
    fi
    # bail out if the batch died for any other reason
    if ! pgrep -f phase_sta_batch.sh > /dev/null 2>&1; then
        echo "=== batch is no longer running at $(date -Is) ==="
        echo -n "dp1 sections: "; grep -c '^==== seq ' "$RPT" 2>/dev/null
        exit 2
    fi
    # safety bound: 3 h is well past dp1's projected finish
    [ $(( $(date +%s) - start )) -gt 10800 ] && {
        echo "=== watcher timed out after 3 h ==="; exit 3; }
    sleep 10
done
