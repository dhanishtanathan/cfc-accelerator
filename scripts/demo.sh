#!/usr/bin/env bash
# demo.sh — open the project's artifacts visually (RTL, waveforms, layout, figures).
# Run from WSL (Ubuntu-24.04, Windows 11 + WSLg: GUI windows appear on the Windows desktop).
#
# Usage:
#   scripts/demo.sh rtl              # list + open the RTL sources
#   scripts/demo.sh wave  [dp]       # RTL sim -> GTKWave  (default dp2_8b_lut)
#   scripts/demo.sh layout [dp]      # final GDSII in KLayout with SKY130 layer colors
#   scripts/demo.sh figs             # all result figures in the Windows image viewer
#   scripts/demo.sh ppa              # print the final PPA table to the terminal
#   dp = dp1_16b_lut | dp2_8b_lut | dp3_8b_pwl | dp4_4b_pwl | lstm_8b_lut
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
DP="${2:-dp2_8b_lut}"

# per-design-point testbench parameters (same as run_verif.sh)
declare -A ARGS=(
  [dp1_16b_lut]="-Ptb_cfc_cell.W=16 -Ptb_cfc_cell.F=10 -Ptb_cfc_cell.NL=1 -Ptb_cfc_cell.LUT_BITS=8"
  [dp2_8b_lut]="-Ptb_cfc_cell.W=8  -Ptb_cfc_cell.F=4  -Ptb_cfc_cell.NL=1 -Ptb_cfc_cell.LUT_BITS=6"
  [dp3_8b_pwl]="-Ptb_cfc_cell.W=8  -Ptb_cfc_cell.F=4  -Ptb_cfc_cell.NL=0"
  [dp4_4b_pwl]="-Ptb_cfc_cell.W=4  -Ptb_cfc_cell.F=2  -Ptb_cfc_cell.NL=0"
)

top_of() {  # design-point name -> synthesized top module name
  if [ "$1" = lstm_8b_lut ]; then echo lstm_top_8b_lut; else echo "cfc_top_$1"; fi
}

case "${1:-help}" in

  rtl)
    echo "RTL sources:"
    ls -la "$REPO"/rtl/src/
    echo
    echo "Key files (in build order):"
    echo "  rtl/src/cfc_fixedpoint_spec.vh  - fixed-point contract, written BEFORE the RTL"
    echo "  rtl/src/cfc_cell.v              - the CfC cell: folded single-MAC + PWL/LUT gating"
    echo "  rtl/src/lstm_cell.v             - R1 baseline: LSTM on the identical microarchitecture"
    echo "  rtl/tb/tb_cfc_cell.v            - bit-exact testbench vs the PyTorch reference"
    if command -v code >/dev/null 2>&1; then
      code "$REPO/rtl/src/cfc_fixedpoint_spec.vh" "$REPO/rtl/src/cfc_cell.v" "$REPO/rtl/src/lstm_cell.v"
    else
      echo "(install VS Code + WSL extension for syntax-highlighted viewing, or: less rtl/src/cfc_cell.v)"
    fi
    ;;

  wave)
    if [ "$DP" = lstm_8b_lut ]; then
      SRC="src/lstm_cell.v tb/tb_lstm_cell.v"; PARAMS="-Ptb_lstm_cell.WDIR=\"$REPO/rtl/tb/vectors/lstm_8b_lut\""
    else
      [ -n "${ARGS[$DP]:-}" ] || { echo "unknown design point: $DP"; exit 1; }
      SRC="src/cfc_cell.v tb/tb_cfc_cell.v"; PARAMS="${ARGS[$DP]} -Ptb_cfc_cell.WDIR=\"$REPO/rtl/tb/vectors/$DP\""
    fi
    WDIR="$REPO/rtl/tb/waves/$DP"; mkdir -p "$WDIR"
    VCD="$(ls "$WDIR"/*.vcd 2>/dev/null | head -1)"
    if [ -z "$VCD" ]; then
      echo "== simulating $DP (bit-exact testbench, +dump) =="
      ( cd "$REPO/rtl" && eval iverilog -g2012 -o "$WDIR/tb.vvp" $PARAMS $SRC ) || exit 1
      ( cd "$WDIR" && vvp tb.vvp +dump ) || exit 1
      VCD="$(ls "$WDIR"/*.vcd | head -1)"
    fi
    echo "== opening $VCD in GTKWave =="
    echo "   suggested signals: clk, start, done, h_out / state regs, the MAC accumulator"
    gtkwave "$VCD" >/dev/null 2>&1 &
    ;;

  layout)
    TOP="$(top_of "$DP")"
    GDS="$REPO/hardware/runs/$DP/ppa/final/gds/$TOP.gds"
    [ -f "$GDS" ] || { echo "no GDS at $GDS"; exit 1; }
    LYP="$(ls "$HOME"/.volare/volare/sky130/versions/*/sky130A/libs.tech/klayout/tech/sky130A.lyp 2>/dev/null | head -1)"
    echo "== opening $TOP final GDSII in KLayout =="
    if [ -n "$LYP" ]; then klayout -l "$LYP" "$GDS" >/dev/null 2>&1 &
    else klayout "$GDS" >/dev/null 2>&1 & fi
    ;;

  figs)
    for png in "$REPO"/algorithm/results/*.png "$REPO"/docs/figures/*.png "$REPO"/hardware/reports/*.png; do
      [ -f "$png" ] || continue
      echo "opening $(basename "$png")"
      explorer.exe "$(wslpath -w "$png")" 2>/dev/null
      sleep 0.4
    done
    ;;

  ppa)
    column -s, -t < "$REPO/hardware/reports/ppa.csv" | less -S
    ;;

  *)
    sed -n '2,12p' "$0"
    ;;
esac
