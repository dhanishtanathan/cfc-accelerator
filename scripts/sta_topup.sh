#!/usr/bin/env bash
# sta_topup.sh — measure only the sequences a design point is missing, then
# merge them into its existing report to reach a genuine full-N result.
#
# WHY: a 16-VCD OpenSTA session on a 16-bit point accumulates ~10.4 GB against
# 10.9 GB of RAM and thrashes, degrading from ~8 min/sequence to ~35. Most of
# that cost is the accumulation, not the per-sequence work. Measuring only the
# missing sequences in a fresh session keeps the footprint small, so the
# remainder completes in minutes rather than hours.
#
# This does NOT invent or extrapolate anything: every sequence in the final
# report is a real annotated measurement of that sequence, produced by the same
# sta_power_multi.tcl at the same corner as all the others. The merge is
# checked afterwards — the result must contain each sequence index exactly once
# or the script refuses to install it.
#
# Usage: bash scripts/sta_topup.sh <design_point> <seq_index>...
#   e.g. bash scripts/sta_topup.sh dp1_16b_lut 13 14 15
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
DP="${1:?usage: sta_topup.sh <design_point> <seq_index>...}"; shift
[ $# -gt 0 ] || { echo "no sequence indices given"; exit 1; }

sta_live=$(pgrep -x sta | head -1)
[ -n "$sta_live" ] && { echo "REFUSING: sta live as PID $sta_live"; exit 1; }

case "$DP" in
  dp1_16b_lut)  TOP=cfc_top_dp1_16b_lut ;;
  dp6_16b_pwl)  TOP=cfc_top_dp6_16b_pwl ;;
  dp2_8b_lut|dp2_8b_lut_ungated|dp2_8b_lut_iso48) TOP=cfc_top_dp2_8b_lut ;;
  dp3_8b_pwl)   TOP=cfc_top_dp3_8b_pwl ;;
  dp4_4b_pwl)   TOP=cfc_top_dp4_4b_pwl ;;
  dp5_4b_lut)   TOP=cfc_top_dp5_4b_lut ;;
  lstm_8b_lut)  TOP=lstm_top_8b_lut ;;
  *) echo "unknown design point: $DP"; exit 1 ;;
esac

WORK="$ROOT/hardware/runs/gl_power/multi/$DP"
RUN_DIR="$ROOT/hardware/runs/$DP/ppa"
RPT="$ROOT/hardware/reports/power_multi_$DP.rpt"
PDK_ROOT=$(python3 -c "import json; print(json.load(open(
    '$ROOT/hardware/runs/dp2_8b_lut/ppa/resolved.json'))['PDK_ROOT'])")
LIB_TT="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"

VCD_LIST=""
for k in "$@"; do
    p="$WORK/seq$k.vcd.pins"
    [ -s "$p" ] || { echo "missing VCD for seq$k ($p)"; exit 1; }
    VCD_LIST="$VCD_LIST $p"
done
echo "=== $DP top-up: sequences $* — started $(date -Is) ==="

TMP="$ROOT/hardware/runs/gl_power/topup_$DP.rpt"
( cd "$HOME/openlane2" && \
  TOP="$TOP" RUN_DIR="$RUN_DIR" LIB_TT="$LIB_TT" VCD_LIST="$VCD_LIST" \
  nix-shell --run "sta -no_init -exit $ROOT/scripts/sta_power_multi.tcl" ) \
    > "$TMP" 2>&1
rc=$?
n_new=$(grep -c '^==== seq ' "$TMP" || true)
echo "   top-up session rc=$rc, $n_new/$# sequences annotated"
[ "$rc" -eq 0 ] && [ "$n_new" -eq "$#" ] || {
    echo "!! top-up failed — leaving the existing report untouched"
    tail -20 "$TMP"; exit 1; }

# merge: existing report, then the new file from its first seq section onward
# (its vectorless section is a duplicate of the same corner and is dropped).
# With no existing report this is the first chunk, so the new file becomes the
# base and keeps its vectorless header.
MERGED="$ROOT/hardware/runs/gl_power/merged_$DP.rpt"
if [ -s "$RPT" ]; then
    cat "$RPT" > "$MERGED"
    sed -n '/^==== seq /,$p' "$TMP" >> "$MERGED"
else
    echo "   no existing report — this chunk starts one"
    cp "$TMP" "$MERGED"
fi

python3 - "$MERGED" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
idx = [int(m.group(1)) for m in re.finditer(r'^==== seq seq(\d+)\.vcd', text, re.M)]
dupes = sorted({i for i in idx if idx.count(i) > 1})
out_of_range = sorted({i for i in idx if not 0 <= i < 16})
print(f"   merged report: {len(idx)} sequence sections, "
      f"indices {sorted(set(idx))}")
# these two are always fatal: they mean a sequence was measured twice or the
# wrong VCD was annotated, either of which corrupts the mean
if dupes:
    sys.exit(f"!! duplicate sequence indices {dupes} — refusing")
if out_of_range:
    sys.exit(f"!! out-of-range sequence indices {out_of_range} — refusing")
# an incomplete merge is legitimate mid-campaign (chunked top-ups), so it
# installs, but it is never silently called complete
if len(idx) == 16:
    print("   COMPLETE: sequences 0-15 each present exactly once")
else:
    print(f"   PARTIAL: {len(idx)}/16 so far, still missing "
          f"{sorted(set(range(16)) - set(idx))}")
PY
[ $? -eq 0 ] || { echo "!! merge verification failed — original report kept"; exit 1; }

[ -s "$RPT" ] && cp "$RPT" "$ROOT/hardware/runs/gl_power/prior_$DP.rpt"
mv "$MERGED" "$RPT"
n_now=$(grep -c '^==== seq ' "$RPT")
echo "=== $DP now at $n_now/16 — $(date -Is) ==="
