# Visual walkthrough — how this project was built

Live-demo companion. Every step below opens a real artifact on screen; run all
commands from the repo root in WSL (`cd ~/openlane2/cfc-accelerator`). GUI windows
(GTKWave, KLayout) appear on the Windows desktop via WSLg.

One helper drives everything: `scripts/demo.sh <rtl|wave|layout|figs|ppa> [design-point]`

Suggested demo order = the order the project was actually built.

---

## 1. The algorithm (Phases 1–2): train, quantize, freeze the design space

Show the software side that decided WHAT to build before any Verilog existed.

```bash
scripts/demo.sh figs        # opens every result figure in the Windows image viewer
```

Talk over these figures:
- `phase2_sweep.png` — accuracy of every precision × nonlinearity combination.
  Point at the four frozen design points: dp1 (16b LUT), dp2 (8b LUT),
  dp3 (8b PWL), dp4 (4b PWL).
- `multiseed_accuracy.png` + `accuracy_stats.png` — 5-seed retrains and paired
  DeLong CIs: dp2 is statistically indistinguishable from float; dp4 is fragile.
- `har_benchmark.png` — same conclusions replicated on UCI-HAR (second task).
- `fig_uarch.png` — the folded single-MAC microarchitecture the RTL implements.

Code to open if asked: `algorithm/train.py`, `algorithm/quantize_sweep.py`,
`algorithm/fixedpoint.py` (the fixed-point contract shared with the RTL).

## 2. The RTL (Phase 3): one parameterized CfC cell

```bash
scripts/demo.sh rtl
```

Story: the fixed-point spec (`rtl/src/cfc_fixedpoint_spec.vh`) was written and
frozen BEFORE the datapath was coded. `cfc_cell.v` is one design — parameters
`W/F/NL/LUT_BITS` generate all four design points. `lstm_cell.v` is the R1
baseline on the *identical* microarchitecture, which is what makes the
CfC-vs-LSTM silicon comparison fair.

## 3. Simulation proof (Phase 4): bit-exact vs PyTorch, in GTKWave

```bash
scripts/demo.sh wave dp2_8b_lut     # simulates if needed, then opens GTKWave
```

The console first prints the live verification result:
`PASS ... all 64 cell vectors, 16 sequences x 48 steps, 16 logits bit-exact`.
In GTKWave add: `clk`, the FSM state, the MAC accumulator, `h` state registers —
show one timestep = one folded pass of the single multiplier (1811 cycles).
The point to land: the silicon computes *exactly* the quantized network whose
accuracy was measured in step 1 — no RTL/model gap.

## 4. The silicon (Phase 5): final GDSII in KLayout

```bash
scripts/demo.sh layout dp2_8b_lut       # the headline 8-bit LUT design
scripts/demo.sh layout dp1_16b_lut      # 16-bit: visibly ~2.3x the area
scripts/demo.sh layout dp4_4b_pwl       # 4-bit: the smallest
scripts/demo.sh layout lstm_8b_lut      # LSTM baseline: 1.22x dp2's area
```

Opens the signoff GDSII with SKY130 layer colors. Zoom from full die to
individual standard cells. Numbers to say out loud: DRC 0, LVS 0, setup/hold
clean at all 9 PVT corners, for all five layouts.

Deeper dive (optional): every stage of the flow is preserved under
`hardware/runs/<dp>/ppa/` — synthesis netlist, floorplan, placement, CTS,
routing — you can open intermediate `.def`/`.odb` in OpenROAD's GUI from
`nix-shell` if someone asks "what did the tool actually do".

## 5. The result (Phase 6 + R1–R3): measured PPA and the Pareto frontier

```bash
scripts/demo.sh ppa         # final PPA table in the terminal
```

Then back to the figures already open: `pareto_area/power/energy.png`
(frontier = {dp2, dp4}, LSTM reference marker, N=16 workload whiskers) and
`fig_cfc_vs_lstm.png`. Headline: dp2 = float-level accuracy at 2.3x less area /
2.2x less energy than 16-bit; CfC beats LSTM 1.22x area / 1.12x power at equal
accuracy on the same microarchitecture; vectorless power is 4–67x wrong.

---

## Cheat sheet

| What | Command |
|---|---|
| All figures | `scripts/demo.sh figs` |
| RTL sources | `scripts/demo.sh rtl` |
| Waveform, any dp | `scripts/demo.sh wave dp4_4b_pwl` |
| Layout, any dp | `scripts/demo.sh layout dp3_8b_pwl` |
| PPA table | `scripts/demo.sh ppa` |

Design points: `dp1_16b_lut` `dp2_8b_lut` `dp3_8b_pwl` `dp4_4b_pwl` `lstm_8b_lut`.
First `wave` run per design point simulates (~1–4 min); after that the VCD is
cached in `rtl/tb/waves/` (gitignored). dp2's VCD is pre-generated.
