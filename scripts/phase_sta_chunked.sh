#!/usr/bin/env bash
# phase_sta_chunked.sh — measure a design point's 16 sequences in small OpenSTA
# sessions instead of one big one.
#
# WHY: a 16-VCD session on a 16-bit point accumulates ~10.4 GB against 10.9 GB
# of RAM and thrashes — dp1 degraded from ~8 to ~35 min/sequence and took over
# 3 h to reach 13/16. A 3-VCD session peaks at 4.2 GB with no swapping at all.
# The accumulation is the cost, not the per-sequence work, so chunking turns a
# multi-hour thrash into well under an hour.
#
# Each chunk is a genuine annotated measurement of its sequences by the same
# sta_power_multi.tcl at the same corner as every other point. sta_topup.sh
# merges each chunk and refuses to install a result containing a duplicate or
# out-of-range sequence index. This script additionally requires the final
# report to hold exactly 16 sections before declaring success.
#
# Usage: bash scripts/phase_sta_chunked.sh <design_point> [chunk_size]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
DP="${1:?usage: phase_sta_chunked.sh <design_point> [chunk_size]}"
SZ="${2:-4}"

RPT="hardware/reports/power_multi_${DP}.rpt"
WORK="hardware/runs/gl_power/multi/$DP"
banked=$(ls "$WORK"/seq*.vcd.pins 2>/dev/null | wc -l)
[ "$banked" -eq 16 ] || {
  echo "REFUSING: $DP has $banked/16 banked VCDs"; exit 1; }

# only measure what is missing, so a rerun after an interruption is cheap
have=$(grep -oE '^==== seq seq[0-9]+' "$RPT" 2>/dev/null \
       | grep -oE '[0-9]+' | sort -n | tr '\n' ' ')
echo "=== $DP: already measured: ${have:-none} ==="
todo=()
for k in $(seq 0 15); do
    case " $have " in *" $k "*) ;; *) todo+=("$k") ;; esac
done
[ ${#todo[@]} -eq 0 ] && { echo "nothing to do — already 16/16"; exit 0; }
echo "=== to measure: ${todo[*]} (chunks of $SZ) ==="

start=$(date +%s)
i=0
while [ $i -lt ${#todo[@]} ]; do
    chunk=("${todo[@]:$i:$SZ}")
    echo
    echo "---- chunk: ${chunk[*]} ----"
    bash scripts/sta_topup.sh "$DP" "${chunk[@]}"
    rc=$?
    [ $rc -eq 0 ] || { echo "!! chunk ${chunk[*]} failed (rc=$rc) — stopping"; exit $rc; }
    i=$((i + SZ))
done

n=$(grep -c '^==== seq ' "$RPT" 2>/dev/null || echo 0)
mins=$(( ($(date +%s) - start) / 60 ))
echo
if [ "$n" -ne 16 ]; then
    echo "!! $DP finished chunks but report has $n/16 sections"; exit 1
fi
echo "=== $DP COMPLETE: 16/16 in ${mins} min ==="
python3 scripts/summarize_power_multi.py
