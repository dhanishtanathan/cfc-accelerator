#!/usr/bin/env bash
# run_verif.sh — Phase 4: run the bit-exact testbench for all frozen design points.
# Usage: scripts/run_verif.sh          (from repo root)
set -u
cd "$(dirname "$0")/../rtl"

declare -A ARGS=(
  [dp1_16b_lut]="-Ptb_cfc_cell.W=16 -Ptb_cfc_cell.F=10 -Ptb_cfc_cell.NL=1 -Ptb_cfc_cell.LUT_BITS=8"
  [dp2_8b_lut]="-Ptb_cfc_cell.W=8  -Ptb_cfc_cell.F=4  -Ptb_cfc_cell.NL=1 -Ptb_cfc_cell.LUT_BITS=6"
  [dp3_8b_pwl]="-Ptb_cfc_cell.W=8  -Ptb_cfc_cell.F=4  -Ptb_cfc_cell.NL=0"
  [dp4_4b_pwl]="-Ptb_cfc_cell.W=4  -Ptb_cfc_cell.F=2  -Ptb_cfc_cell.NL=0"
  [dp5_4b_lut]="-Ptb_cfc_cell.W=4  -Ptb_cfc_cell.F=2  -Ptb_cfc_cell.NL=1 -Ptb_cfc_cell.LUT_BITS=4"
  [dp6_16b_pwl]="-Ptb_cfc_cell.W=16 -Ptb_cfc_cell.F=10 -Ptb_cfc_cell.NL=0"
)

fail=0
for dp in dp1_16b_lut dp2_8b_lut dp3_8b_pwl dp4_4b_pwl dp5_4b_lut dp6_16b_pwl; do
  echo "=== $dp ==="
  iverilog -g2012 -o "/tmp/tb_$dp.vvp" ${ARGS[$dp]} \
    -Ptb_cfc_cell.WDIR="\"tb/vectors/$dp\"" \
    src/cfc_cell.v tb/tb_cfc_cell.v || { fail=1; continue; }
  vvp "/tmp/tb_$dp.vvp" | tee "/tmp/tb_$dp.log"
  grep -q "^PASS" "/tmp/tb_$dp.log" || fail=1
done

# R1 hardware baseline: LSTM cell at the dp2 format (8-bit, 6-bit LUT)
echo "=== lstm_8b_lut ==="
iverilog -g2012 -o /tmp/tb_lstm_8b_lut.vvp \
  -Ptb_lstm_cell.WDIR="\"tb/vectors/lstm_8b_lut\"" \
  src/lstm_cell.v tb/tb_lstm_cell.v || fail=1
vvp /tmp/tb_lstm_8b_lut.vvp | tee /tmp/tb_lstm_8b_lut.log
grep -q "^PASS" /tmp/tb_lstm_8b_lut.log || fail=1

echo
if [ $fail -eq 0 ]; then echo "ALL DESIGN POINTS PASS (bit-exact)"; else echo "VERIFICATION FAILED"; exit 1; fi
