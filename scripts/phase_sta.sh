#!/usr/bin/env bash
# phase_sta.sh — Stage C, part 2: the OpenSTA power annotation for ONE point.
#
# Assumes phase_gls_parallel.sh has already banked all 16 per-sequence VCDs,
# so run_gl_power_multi.sh reports "reusing existing VCD" for every sequence
# and goes straight to its single OpenSTA session. The measurement path is
# therefore the unmodified, already-validated one.
#
# OpenSTA is the memory consumer (4-5 GB) and the documented OOM risk (R5-4,
# CLAUDE.md 12). This script enforces the invariant that matters: it REFUSES
# to start if any other sta session is live. It also samples peak RSS while
# running, so the headroom for overlapping other work is a measured number
# rather than an assumption.
#
# Usage: bash scripts/phase_sta.sh <design_point>
# Peak RSS is appended to hardware/reports/sta_peak_rss.csv
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
DP="${1:?usage: phase_sta.sh <design_point>}"

sta_live=$(pgrep -x sta | head -1)
[ -n "$sta_live" ] && {
  echo "REFUSING: an OpenSTA session is already live as PID $sta_live"; exit 1; }
camp=$(pgrep -f "run_gl_power_multi.sh" | head -1)
[ -n "$camp" ] && {
  echo "REFUSING: a campaign is already running as PID $camp"; exit 1; }

WORK="$ROOT/hardware/runs/gl_power/multi/$DP"
banked=$(ls "$WORK"/seq*.vcd.pins 2>/dev/null | wc -l)
echo "=== $DP: $banked/16 sequences banked ==="
[ "$banked" -eq 16 ] || {
  echo "REFUSING: need 16 banked sequences, have $banked"
  echo "  run: bash scripts/phase_gls_parallel.sh 8 $DP"; exit 1; }

# ---- peak-RSS sampler (background, dies with this script) ------------------
PEAKFILE=$(mktemp)
echo 0 > "$PEAKFILE"
(
  while :; do
    cur=$(ps -eo rss,comm --no-headers 2>/dev/null \
          | awk '$2=="sta" {s+=$1} END {print s+0}')
    sysused=$(free -m | awk '/^Mem:/ {print $3}')
    prev=$(cut -d, -f1 "$PEAKFILE" 2>/dev/null || echo 0)
    [ -z "$prev" ] && prev=0
    if [ "${cur:-0}" -gt "$prev" ]; then echo "$cur,$sysused" > "$PEAKFILE"; fi
    sleep 5
  done
) &
SAMPLER=$!
trap 'kill "$SAMPLER" 2>/dev/null; rm -f "$PEAKFILE"' EXIT

echo "=== $DP: OpenSTA session starting $(date -Is) ==="
start=$(date +%s)
KEEP_VCD="${KEEP_VCD:-0}" bash scripts/run_gl_power_multi.sh "$DP"
rc=$?
end=$(date +%s)

kill "$SAMPLER" 2>/dev/null
peak_kb=$(cut -d, -f1 "$PEAKFILE"); sysmb=$(cut -d, -f2 "$PEAKFILE")
peak_mb=$(( ${peak_kb:-0} / 1024 ))
mins=$(( (end - start) / 60 ))

echo "=== $DP finished rc=$rc in ${mins} min ==="
echo "    peak OpenSTA RSS: ${peak_mb} MB (system used at that moment: ${sysmb:-?} MB)"

# rc=0 is NOT sufficient evidence that anything was measured: a design point
# absent from run_gl_power_multi.sh's own list used to fall straight through
# its loop and exit 0 having done no work at all. Confirm the report exists and
# is complete before recording a success.
RPT="$ROOT/hardware/reports/power_multi_${DP}.rpt"
n_sec=$(grep -c '^==== seq ' "$RPT" 2>/dev/null || echo 0)
if [ "$rc" -eq 0 ] && [ "${n_sec:-0}" -ne 16 ]; then
    echo "!! $DP: rc=0 but the report has ${n_sec:-0}/16 sequence sections"
    echo "   (missing report => the point ran no OpenSTA session at all)"
    rc=1
fi

CSV="$ROOT/hardware/reports/sta_peak_rss.csv"
[ -f "$CSV" ] || echo "design_point,peak_sta_rss_mb,sys_used_mb,minutes,rc,sections" > "$CSV"
echo "$DP,${peak_mb},${sysmb:-},${mins},$rc,${n_sec:-0}" >> "$CSV"
exit "$rc"
