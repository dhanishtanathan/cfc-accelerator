#!/usr/bin/env bash
# run_gl_power_multi.sh — R3: per-sequence activity-driven power for every
# design point (4 CfC points + the R1 LSTM baseline).
#
# Extends run_gl_power.sh from a single pooled 2-sequence stimulus to
# NSEQ_TOTAL (default 16) INDIVIDUALLY-measured reference sequences:
#   1. One gate-level sim per sequence (bit-exact check per run; a mismatch
#      aborts) -> per-sequence VCD, net names rewritten to driver pins.
#   2. One OpenSTA session per design point loops all per-sequence VCDs
#      (sta_power_multi.tcl) at nom SPEF + tt_025C_1v80.
#   3. scripts/summarize_power_multi.py turns the reports into
#      hardware/reports/power_workload.{csv,json} (mean/std/min/max per dp).
#
# Output: hardware/reports/power_multi_<dp>.rpt. Per-seq VCDs live under
# hardware/runs/gl_power/multi/ (gitignored); deleted unless KEEP_VCD=1.
# Resume-safe: finished per-sequence sims are reused.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NSEQ_TOTAL="${NSEQ_TOTAL:-16}"
NSTEP=48
WORK="$ROOT/hardware/runs/gl_power/multi"
REPORTS="$ROOT/hardware/reports"
mkdir -p "$WORK" "$REPORTS"

PDK_ROOT=$(python3 -c "import json; print(json.load(open(
    '$ROOT/hardware/runs/dp2_8b_lut/ppa/resolved.json'))['PDK_ROOT'])")
CELL_V="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/verilog"
LIB_TT="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"

# GLS power-up fix: see run_gl_power.sh (X-pessimism through resetless flops).
PRIMS="$WORK/primitives_init0.v"
sed 's/^\(\s*\)reg Q\s*;/\1reg Q; initial Q = 1'"'"'b0;/' \
    "$CELL_V/primitives.v" > "$PRIMS"

#     name                top                  W  period vecdir      extra
# ORDER MATTERS: the 16-bit points (dp1, dp6) produce ~2.5x larger VCDs and
# have a documented history of OpenSTA OOM (R5-4). They run LAST so a failure
# there does not cost the cheaper points' results — and the script is
# resume-safe, so a rerun picks up where it stopped.
#
# vecdir is the stimulus directory, usually the point's own name. It is a
# separate field because dp2_8b_lut_ungated (the R5-9 paired control) has no
# vectors of its own: clock gating is a synthesis transform, so it takes
# dp2_8b_lut's stimulus and differs only in the netlist, which is the thing
# being compared. That point was missing from this list entirely, so its power
# was never measured even after its sims were run.
DPS=("dp2_8b_lut          cfc_top_dp2_8b_lut    8 32 dp2_8b_lut  "
     "dp4_4b_pwl          cfc_top_dp4_4b_pwl    4 25 dp4_4b_pwl  "
     "dp5_4b_lut          cfc_top_dp5_4b_lut    4 25 dp5_4b_lut  "
     "dp3_8b_pwl          cfc_top_dp3_8b_pwl    8 33 dp3_8b_pwl  "
     "dp2_8b_lut_ungated  cfc_top_dp2_8b_lut    8 32 dp2_8b_lut  "
     "dp2_8b_lut_iso48    cfc_top_dp2_8b_lut    8 48 dp2_8b_lut  "
     "lstm_8b_lut         lstm_top_8b_lut       8 32 lstm_8b_lut -DGL_LSTM"
     "dp1_16b_lut         cfc_top_dp1_16b_lut  16 48 dp1_16b_lut "
     "dp6_16b_pwl         cfc_top_dp6_16b_pwl  16 48 dp6_16b_pwl ")

# Optional filter: run_gl_power_multi.sh dp2_8b_lut lstm_8b_lut
FILTER=("$@")
# A name that matches nothing used to fall straight through the loop and exit 0
# having measured nothing at all — which reads downstream as "no report" rather
# than as a failure. Track what actually matched and fail loudly instead.
MATCHED=""

for entry in "${DPS[@]}"; do
    read -r DP TOP W PERIOD VECDIR EXTRA <<< "$entry"
    if [ ${#FILTER[@]} -gt 0 ]; then
        keep=0
        for f in "${FILTER[@]}"; do [ "$f" = "$DP" ] && keep=1; done
        [ $keep -eq 1 ] || continue
    fi
    MATCHED="$MATCHED $DP"
    RUN_DIR="$ROOT/hardware/runs/$DP/ppa"
    NL="$RUN_DIR/final/nl/$TOP.nl.v"
    if [ ! -f "$NL" ]; then
        echo "== $DP: netlist missing ($NL) — skipping"
        continue
    fi
    mkdir -p "$WORK/$DP"

    VCD_LIST=""
    for ((k = 0; k < NSEQ_TOTAL; k++)); do
        VCD="$WORK/$DP/seq$k.vcd"
        SIMLOG="$WORK/$DP/seq$k.simlog"
        if [ -s "$VCD.pins" ] && grep -q "PASS GL" "$SIMLOG" 2>/dev/null; then
            echo "== $DP seq$k: reusing existing VCD (GLS already passed)"
        else
            echo "== $DP seq$k: GLS (1 seq x $NSTEP steps @ ${PERIOD}ns)"
            iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY='#1' \
                -DGL_TOP="$TOP" -DGL_W="$W" -DGL_IN=12 -DGL_H=16 \
                -DGL_PERIOD="$PERIOD" \
                -DGL_WDIR="\"$ROOT/rtl/tb/vectors/$VECDIR\"" \
                -DGL_VCD="\"$VCD\"" \
                -DGL_NSEQ=1 -DGL_NSTEP="$NSTEP" -DGL_SEQ0="$k" \
                $EXTRA \
                -o "$WORK/$DP/seq$k.vvp" \
                "$PRIMS" "$CELL_V/sky130_fd_sc_hd.v" \
                "$NL" "$ROOT/rtl/tb/tb_gl_power.v"
            vvp "$WORK/$DP/seq$k.vvp" > "$SIMLOG" 2>&1
            grep -q "PASS GL" "$SIMLOG" || {
                echo "!! $DP seq$k gate-level sim NOT bit-exact — aborting"
                tail -5 "$SIMLOG"; exit 1; }
            python3 "$ROOT/scripts/vcd_rename_nets.py" "$NL" "$LIB_TT" \
                "$VCD" "$VCD.pins" >> "$SIMLOG"
            rm -f "$VCD" "$WORK/$DP/seq$k.vvp"
        fi
        VCD_LIST="$VCD_LIST $VCD.pins"
    done

    echo "== $DP: OpenSTA per-sequence power ($NSEQ_TOTAL VCDs, one session)"
    ( cd "$HOME/openlane2" && \
      TOP="$TOP" RUN_DIR="$RUN_DIR" LIB_TT="$LIB_TT" VCD_LIST="$VCD_LIST" \
      nix-shell --run "sta -no_init -exit $ROOT/scripts/sta_power_multi.tcl" ) \
        > "$REPORTS/power_multi_$DP.rpt" 2>&1
    n_ann=$(grep -c "^==== seq " "$REPORTS/power_multi_$DP.rpt" || true)
    [ "$n_ann" -eq "$NSEQ_TOTAL" ] || {
        echo "!! $DP: expected $NSEQ_TOTAL annotated sections, got $n_ann"
        tail -20 "$REPORTS/power_multi_$DP.rpt"; exit 1; }
    echo "   -> $REPORTS/power_multi_$DP.rpt ($n_ann sequences)"

    [ "${KEEP_VCD:-0}" = "1" ] || rm -f "$WORK/$DP"/seq*.vcd.pins
done

if [ ${#FILTER[@]} -gt 0 ] && [ -z "$MATCHED" ]; then
    echo "!! no design point matched: ${FILTER[*]}"
    echo "   known points:"
    for entry in "${DPS[@]}"; do read -r d _ <<< "$entry"; echo "     $d"; done
    exit 1
fi

python3 "$ROOT/scripts/summarize_power_multi.py"
echo "=== multi-sequence power done ==="
