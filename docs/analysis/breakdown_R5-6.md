# R5-6 — Per-block area breakdown (signoff netlist)

**Method.** `scripts/breakdown.py` parses the final gate-level netlist
(`hardware/runs/<dp>/ppa/final/nl/*.nl.v`), in which register output nets keep
their RTL names while combinational nets are anonymized. Sequential cells are
grouped by named Q-net; combinational cells are attributed structurally by
(backward fan-in support, forward fan-out endpoints). The weight/bias ROM read
path is uniquely identifiable: it is the only datapath logic whose entire fan-in
support is the FSM address counters (proj/oidx/iidx) with no data dependence.
Cell areas are priced from the volare sky130A `sky130_fd_sc_hd__tt_025C_1v80`
liberty. Physical cells (decap/fill/tap/diode) are excluded from logic area.
Unclassified residue: 4.3–5.2 % (CfC points), 10.1 % (LSTM).

**Outputs.** `hardware/reports/breakdown.{json,csv,png}`.

## Share of logic cell area

| Block | dp1_16b_lut | dp2_8b_lut | dp3_8b_pwl | dp4_4b_pwl | lstm_8b_lut |
|---|---:|---:|---:|---:|---:|
| pre-activation regs (incl. hold mux) | 18.6% | 21.8% | 23.8% | 22.6% | 15.4% |
| MAC datapath | 17.6% | 17.6% | 17.7% | 16.2% | 13.1% |
| weight/bias ROM + addressing | 17.1% | 16.7% | 15.6% | 19.2% | 12.6% |
| activation + blend | 16.9% | 11.6% | 9.7% | 8.9% | 14.2% |
| state regs (h+x+c) + output regs + acc | 18.1% | 18.5% | 19.1% | 17.8% | 18.8% |
| control FSM | 5.3% | 6.6% | 7.3% | 8.0% | 13.6% |
| clock tree | 2.0% | 2.3% | 2.3% | 2.2% | 2.1% |

Total logic area: dp1 140.3 kµm², dp2 63.5 kµm², dp3 66.3 kµm², dp4 35.0 kµm²,
LSTM 77.9 kµm² (vs `ppa.csv` cell areas 150.3/66.0/68.7/36.2/80.5 kµm²; the gap
is tap/diode/physical accounting — state which basis is used in any comparison).

## What this settles

1. **S1 (CHANGES.md) — the ROM-dominance hypothesis is REJECTED.** The
   `$readmemh` weight/bias ROM synthesizes to 15.6–19.2 % of logic area — a
   significant but clearly non-dominant block. The near-constant
   cells-per-weight-bit ratio that motivated S1 is explained by *every* block
   scaling together with word width (registers, MAC, ROM all carry W-bit words),
   not by a dominant ROM.
2. **The 16→8 bit area reduction is uniform, not a ROM artifact.** From dp1 to
   dp2: ROM 24.0→10.6 kµm² (2.27×), MAC 24.8→11.2 (2.21×), pre-activation regs
   26.0→13.9 (1.88×), activation 23.7→7.4 (3.2×, LUT depth also halves). The
   headline 2.28× total is a genuine whole-datapath effect.
3. **The existing claim "area benefit concentrated in registers and
   interconnect rather than the multiplier array" is CONFIRMED in aggregate:**
   registers + hold muxes + clock tree are the largest coherent group at every
   point (dp2: pre-act 21.8 % + state 12.6 % + output 5.0 % + acc 0.9 % + clock
   2.3 % ≈ 42.6 % of logic), vs MAC 17.6 %.
4. **The largest single block everywhere is the pre-activation register file
   with its hold/recirculation muxes** (18.6–23.8 %) — the exact logic that
   enable-conditioned coding (R5-9 clock gating) targets. This is the area-side
   counterpart of the 64–75 % clock+sequential power finding.
5. dp1's activation block (16.9 %) reflects the 256-entry × 16-bit LUTs; at dp4
   the PWL activation is 8.9 % — nonlinearity choice moves ≤8 % of area.

**Paper impact.** The architecture section can now state the register-dominance
mechanism with a table; S1's "measuring the ROM" objection is answered with
data; the SRAM-vs-ROM limitation (S2) should still be stated, but scaled to a
~17 % block, not a dominant one.
