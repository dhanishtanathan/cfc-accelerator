#!/usr/bin/env bash
# run_gl_power.sh — activity-driven post-layout power for every design point.
#
# Per design point:
#   1. Gate-level sim (Icarus) of the post-layout netlist with real PhysioNet
#      reference sequences at the signoff clock  -> VCD  (tb_gl_power.v also
#      re-checks bit-exactness at netlist level; any mismatch aborts).
#   2. vcd_rename_nets.py: rewrite VCD net names to driver pins so OpenSTA
#      annotates every net (OpenSTA 2.6 matches pins, not nets).
#   3. OpenSTA (nix-shell) sta_power.tcl: report_power at nom SPEF +
#      tt_025C_1v80, vectorless AND activity-annotated, at the same corner.
#
# Output: hardware/reports/power_<dp>.rpt  (committed evidence).
# VCDs live under hardware/runs/gl_power/ (gitignored) and are deleted unless
# KEEP_VCD=1. NSEQ (default 2) sets how many reference sequences drive the sim.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NSEQ="${NSEQ:-2}"
NSTEP=48
WORK="$ROOT/hardware/runs/gl_power"
REPORTS="$ROOT/hardware/reports"
mkdir -p "$WORK" "$REPORTS"

PDK_ROOT=$(python3 -c "import json; print(json.load(open(
    '$ROOT/hardware/runs/dp2_8b_lut/ppa/resolved.json'))['PDK_ROOT'])")
CELL_V="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/verilog"
LIB_TT="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"

# The netlists use resetless dfxtp flops (reset is synthesized into logic), and
# the PDK's sequential UDPs power up X. X-pessimism through never-reset counter
# bits can wedge the whole sim (seen on dp1). Standard GLS fix: patch the UDPs
# to power up at 0; the TB's pre-dump warm-up step makes the choice irrelevant
# to both the bit-exact check and the captured activity.
PRIMS="$WORK/primitives_init0.v"
sed 's/^\(\s*\)reg Q\s*;/\1reg Q; initial Q = 1'"'"'b0;/' \
    "$CELL_V/primitives.v" > "$PRIMS"

#         name          W  period(ns)
DPS=("dp1_16b_lut      16  48"
     "dp2_8b_lut        8  32"
     "dp3_8b_pwl        8  33"
     "dp4_4b_pwl        4  25")

for entry in "${DPS[@]}"; do
    read -r DP W PERIOD <<< "$entry"
    TOP="cfc_top_$DP"
    RUN_DIR="$ROOT/hardware/runs/$DP/ppa"
    NL="$RUN_DIR/final/nl/$TOP.nl.v"
    VCD="$WORK/$DP.vcd"

    # Resume support: a crash during the STA step leaves a valid VCD behind —
    # reuse it instead of redoing the (slow) gate-level sim.
    if [ -s "$VCD.pins" ] && grep -q "PASS GL" "$WORK/$DP.simlog" 2>/dev/null; then
        echo "=== $DP: reusing existing $VCD.pins (GLS already passed) ==="
    else
    echo "=== $DP: GLS ($NSEQ seqs x $NSTEP steps @ ${PERIOD}ns) ==="

    iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY='#1' \
        -DGL_TOP="$TOP" -DGL_W="$W" -DGL_IN=12 -DGL_H=16 \
        -DGL_PERIOD="$PERIOD" \
        -DGL_WDIR="\"$ROOT/rtl/tb/vectors/$DP\"" \
        -DGL_VCD="\"$VCD\"" \
        -DGL_NSEQ="$NSEQ" -DGL_NSTEP="$NSTEP" \
        -o "$WORK/$DP.vvp" \
        "$PRIMS" "$CELL_V/sky130_fd_sc_hd.v" \
        "$NL" "$ROOT/rtl/tb/tb_gl_power.v"

    vvp "$WORK/$DP.vvp" | tee "$WORK/$DP.simlog"
    grep -q "PASS GL" "$WORK/$DP.simlog" || {
        echo "!! $DP gate-level sim NOT bit-exact — aborting"; exit 1; }

    python3 "$ROOT/scripts/vcd_rename_nets.py" "$NL" "$LIB_TT" \
        "$VCD" "$VCD.pins" | tee -a "$WORK/$DP.simlog"
    fi

    echo "=== $DP: OpenSTA activity-annotated power @ nom_tt_025C_1v80 ==="
    ( cd "$HOME/openlane2" && \
      TOP="$TOP" RUN_DIR="$RUN_DIR" LIB_TT="$LIB_TT" VCD="$VCD.pins" \
      nix-shell --run "sta -no_init -exit $ROOT/scripts/sta_power.tcl" ) \
        > "$REPORTS/power_$DP.rpt" 2>&1
    grep -q "Annotated" "$REPORTS/power_$DP.rpt" || {
        echo "!! $DP: no annotation line in STA report — aborting"; exit 1; }
    grep "Annotated" "$REPORTS/power_$DP.rpt"
    tail -12 "$REPORTS/power_$DP.rpt"

    [ "${KEEP_VCD:-0}" = "1" ] || rm -f "$VCD" "$VCD.pins"
done
echo "=== all design points done ==="
