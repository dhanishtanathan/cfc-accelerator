#!/usr/bin/env bash
# phase_gls_parallel.sh — Stage C, part 1: gate-level sims in parallel.
#
# WHY THIS EXISTS
# run_gl_power_multi.sh interleaves two stages with opposite constraints:
#   * gate-level sim  — 35 MB RSS, one core, ~6.5 min/sequence. 128 of these.
#   * OpenSTA power   — 4-5 GB RSS, one core. 8 of these, and NEVER two at
#                       once (documented OOM history, CLAUDE.md 12 / R5-4).
# Interleaved, the campaign is ~16 h of single-core work on a 16-core machine.
# This script runs ONLY the sim stage, N-wide. The OpenSTA stage stays in
# run_gl_power_multi.sh, strictly serial, unchanged.
#
# This is NOT a reimplementation of the measurement. The iverilog / vvp /
# vcd_rename_nets.py invocations below are byte-identical to
# run_gl_power_multi.sh lines 75-91, and the artifacts land exactly where its
# line-71 reuse check looks for them. Afterwards, run_gl_power_multi.sh reports
# "reusing existing VCD (GLS already passed)" for every sequence and goes
# straight to its OpenSTA session. The bit-exactness abort is preserved: a
# sequence whose simlog lacks "PASS GL" is never banked.
#
# Usage:
#   bash scripts/phase_gls_parallel.sh <jobs> <design_point>...
#   JOBS=8 is the tested setting: 8 x 35 MB leaves the full 4-5 GB headroom an
#   OpenSTA session needs, so this can overlap one if necessary.
#
# Log: hardware/runs/gl_power/gls_parallel.log ; per-seq logs unchanged.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

WORK="$ROOT/hardware/runs/gl_power/multi"
NSEQ_TOTAL="${NSEQ_TOTAL:-16}"
NSTEP=48

#          name                top                  W  period vecdir             extra
DP_TABLE="\
dp2_8b_lut          cfc_top_dp2_8b_lut    8 32 dp2_8b_lut  -
dp4_4b_pwl          cfc_top_dp4_4b_pwl    4 25 dp4_4b_pwl  -
dp5_4b_lut          cfc_top_dp5_4b_lut    4 25 dp5_4b_lut  -
dp3_8b_pwl          cfc_top_dp3_8b_pwl    8 33 dp3_8b_pwl  -
lstm_8b_lut         lstm_top_8b_lut       8 32 lstm_8b_lut -DGL_LSTM
dp2_8b_lut_ungated  cfc_top_dp2_8b_lut    8 32 dp2_8b_lut  -
dp2_8b_lut_iso48    cfc_top_dp2_8b_lut    8 48 dp2_8b_lut  -
dp1_16b_lut         cfc_top_dp1_16b_lut  16 48 dp1_16b_lut -
dp6_16b_pwl         cfc_top_dp6_16b_pwl  16 48 dp6_16b_pwl -"
# dp2_8b_lut_ungated is the R5-9 paired control. It has no vector directory of
# its own and does not need one: clock gating is a synthesis transform, so the
# design is functionally identical to dp2_8b_lut and takes the same stimulus.
# Only the netlist differs, which is precisely the thing being compared.

lookup() { echo "$DP_TABLE" | awk -v d="$1" '$1==d {print; exit}'; }

# ---------------------------------------------------------------- worker mode
if [ "${1:-}" = "--worker" ]; then
    DP="$2"; k="$3"
    read -r _ TOP W PERIOD VECDIR EXTRA <<< "$(lookup "$DP")"
    [ "$EXTRA" = "-" ] && EXTRA=""
    NL="$ROOT/hardware/runs/$DP/ppa/final/nl/$TOP.nl.v"
    VCD="$WORK/$DP/seq$k.vcd"
    SIMLOG="$WORK/$DP/seq$k.simlog"
    PRIMS="$WORK/primitives_init0.v"
    CELL_V="$GLS_CELL_V"
    LIB_TT="$GLS_LIB_TT"

    iverilog -g2012 -DFUNCTIONAL -DUNIT_DELAY='#1' \
        -DGL_TOP="$TOP" -DGL_W="$W" -DGL_IN=12 -DGL_H=16 \
        -DGL_PERIOD="$PERIOD" \
        -DGL_WDIR="\"$ROOT/rtl/tb/vectors/$VECDIR\"" \
        -DGL_VCD="\"$VCD\"" \
        -DGL_NSEQ=1 -DGL_NSTEP="$NSTEP" -DGL_SEQ0="$k" \
        $EXTRA \
        -o "$WORK/$DP/seq$k.vvp" \
        "$PRIMS" "$CELL_V/sky130_fd_sc_hd.v" \
        "$NL" "$ROOT/rtl/tb/tb_gl_power.v" > "$SIMLOG" 2>&1 || {
            echo "COMPILE FAILED" >> "$SIMLOG"
            echo "FAIL $DP seq$k (iverilog)"; exit 1; }

    vvp "$WORK/$DP/seq$k.vvp" >> "$SIMLOG" 2>&1
    if ! grep -q "PASS GL" "$SIMLOG"; then
        echo "FAIL $DP seq$k (NOT bit-exact)"
        rm -f "$VCD" "$WORK/$DP/seq$k.vvp"
        exit 1
    fi
    python3 "$ROOT/scripts/vcd_rename_nets.py" "$NL" "$LIB_TT" \
        "$VCD" "$VCD.pins" >> "$SIMLOG" 2>&1 || {
            echo "FAIL $DP seq$k (vcd rename)"
            rm -f "$VCD" "$VCD.pins" "$WORK/$DP/seq$k.vvp"; exit 1; }
    rm -f "$VCD" "$WORK/$DP/seq$k.vvp"
    echo "ok $DP seq$k"
    exit 0
fi

# ---------------------------------------------------------------- driver mode
JOBS="${1:?usage: phase_gls_parallel.sh <jobs> <design_point>...}"; shift
[ $# -gt 0 ] || { echo "no design points given"; exit 1; }

# A live run_gl_power_multi.sh is only a hazard if it is working on one of the
# points we are about to simulate — then both could run the same sequence at
# once. In the split workflow it is normally an OpenSTA session for an already
# banked point, which is memory-heavy but touches nothing here. So refuse on an
# actual collision, not on mere coexistence.
for live in $(pgrep -f "run_gl_power_multi.sh"); do
    live_args=$(tr '\0' ' ' < "/proc/$live/cmdline" 2>/dev/null) || continue
    for want in "$@"; do
        case " $live_args " in
            *" $want "*)
                echo "REFUSING: PID $live is already working on $want"
                exit 1 ;;
        esac
    done
done

mkdir -p "$WORK"
PDK_ROOT=$(python3 -c "import json; print(json.load(open(
    '$ROOT/hardware/runs/dp2_8b_lut/ppa/resolved.json'))['PDK_ROOT'])")
export GLS_CELL_V="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/verilog"
export GLS_LIB_TT="$PDK_ROOT/sky130A/libs.ref/sky130_fd_sc_hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib"

# GLS power-up fix: X-pessimism through resetless flops (see run_gl_power.sh)
sed 's/^\(\s*\)reg Q\s*;/\1reg Q; initial Q = 1'"'"'b0;/' \
    "$GLS_CELL_V/primitives.v" > "$WORK/primitives_init0.v"

echo "=== building job list ==="
JOBLIST=$(mktemp)
for DP in "$@"; do
    row=$(lookup "$DP")
    [ -n "$row" ] || { echo "  unknown design point: $DP"; exit 1; }
    read -r _ TOP W PERIOD VECDIR EXTRA <<< "$row"
    NL="$ROOT/hardware/runs/$DP/ppa/final/nl/$TOP.nl.v"
    [ -f "$NL" ] || { echo "  $DP: netlist MISSING ($NL)"; exit 1; }
    [ -d "$ROOT/rtl/tb/vectors/$VECDIR" ] || {
        echo "  $DP: vector dir MISSING ($VECDIR)"; exit 1; }
    mkdir -p "$WORK/$DP"

    # drop sequences interrupted mid-simulation before counting
    for s in "$WORK/$DP"/seq*.simlog; do
        [ -e "$s" ] || continue
        grep -q "PASS GL" "$s" 2>/dev/null && continue
        base="${s%.simlog}"
        rm -f "$s" "$base.vcd" "$base.vcd.pins" "$base.vvp"
    done
    for v in "$WORK/$DP"/seq*.vcd; do
        [ -e "$v" ] || continue
        [ -e "$v.pins" ] || rm -f "$v"
    done

    queued=0; banked=0
    for ((k = 0; k < NSEQ_TOTAL; k++)); do
        if [ -s "$WORK/$DP/seq$k.vcd.pins" ] \
           && grep -q "PASS GL" "$WORK/$DP/seq$k.simlog" 2>/dev/null; then
            banked=$((banked + 1))
        else
            echo "$DP $k" >> "$JOBLIST"
            queued=$((queued + 1))
        fi
    done
    echo "  $DP: $banked banked, $queued queued"
done

NJOBS=$(wc -l < "$JOBLIST")
echo "=== running $NJOBS sims, $JOBS at a time — started $(date -Is) ==="
[ "$NJOBS" -eq 0 ] && { echo "nothing to do"; rm -f "$JOBLIST"; exit 0; }

fails=0
while read -r dp k; do echo "$dp $k"; done < "$JOBLIST" \
  | xargs -P "$JOBS" -n 2 bash "$ROOT/scripts/phase_gls_parallel.sh" --worker \
  || fails=1
rm -f "$JOBLIST"

echo "=== verifying — $(date -Is) ==="
missing=0
for DP in "$@"; do
    ok=$(ls "$WORK/$DP"/seq*.vcd.pins 2>/dev/null | wc -l)
    echo "  $DP: $ok/$NSEQ_TOTAL banked"
    [ "$ok" -eq "$NSEQ_TOTAL" ] || missing=1
done
if [ "$missing" -ne 0 ] || [ "$fails" -ne 0 ]; then
    echo "!! some sequences did not complete — inspect the simlogs above"
    exit 1
fi
echo "=== all sequences banked; OpenSTA stage can now run serially ==="
