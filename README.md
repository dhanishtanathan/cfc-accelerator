# CfC Liquid Neural Network Accelerator (SKY130)

A dedicated digital accelerator for the **CfC (Closed-form Continuous-time)
liquid neural network cell**, a recurrent cell that models continuous-time
dynamics in closed form, so it needs no ODE solver. It is written in Verilog and
taken from RTL to signed-off GDSII with the open-source **OpenLane 2 + SkyWater
SKY130** flow.

> 📄 Paper under review at *The Journal of Supercomputing*.

## Why I built it

Always-on edge devices such as wearables and bedside monitors read sensors
that don't always sample on a fixed clock. CfC networks take the time gap
between samples (Δt) as an explicit input. That makes them a natural fit for
irregularly sampled data, but they have to run within a microwatt-scale power
budget. I wanted to find out what a CfC cell costs in real silicon, and which
precision and nonlinearity choices keep it accurate.

The accelerator takes Δt as a first-class hardware input. A 5-bit log-domain
code turns `ta·Δt` into two shift-adds, so supporting variable sampling needs
no multiplier.

## Architecture

- **Folded, weight-stationary datapath.** A single signed MAC is
  time-multiplexed across all four cell projections (`Wa`, `Wb`, `W1`, `W2`).
  The weights live in on-die ROM next to the MAC.
- **Gate-first schedule with exact elision.** The gate projections run first.
  When a gate saturates to exactly 0 or 1, the tanh projection it would have
  multiplied by zero is skipped. The output stays bit-identical.
- **Single-multiply blend.** `ff1·(1−τ) + ff2·τ` is computed as
  `ff1 + τ·(ff2 − ff1)`, which is provably identical in integer arithmetic.
- **Clock-gated state registers** (enable-conditioned, inferred as ICG cells).
- **Design space:** 16/8/4-bit fixed point × LUT/PWL nonlinearities (6 design
  points), plus an LSTM cell on the same microarchitecture as a control.

Every design point is **bit-exact** against a Python fixed-point reference
(`algorithm/fixedpoint.py`). This is checked at RTL and on the post-layout
gate-level netlist.

![Microarchitecture](docs/figures/fig_uarch.png)

## Results

All numbers are post-layout, SKY130, nominal tt / 25 °C / 1.80 V. Power is
activity-annotated from gate-level simulation on 16 real PhysioNet-2012
sequences, not vectorless estimation. All layouts are DRC/LVS clean, with no
setup or hold violations across 9 PVT/RC corners.

Headline (8-bit LUT design point, `dp2_8b_lut`, 31.25 MHz):

- **3.30 µJ per inference** (48-step sequence). Average power is 1.19 mW, cell
  area 60,001 µm², and AUROC 0.790, matching the float model (0.791).
- **About 2.3× lower energy per inference than an Arm Cortex-M4F** (7.74 µJ)
  running the same model. The M4F figure is an *estimate* from CMSIS-NN
  cycle counts and vendor power data, not a measurement.
- **Clock gating cut power by 56.3%** (2.718 → 1.189 mW). This is a
  controlled pair with identical RTL and stimulus where only gating differs.
  Area also fell by 10%.

| Design point | Precision | Nonlinearity | AUROC | Cell area (µm²) | Power (mW) | Energy / inference (µJ) |
|---|---|---|---:|---:|---:|---:|
| dp1_16b_lut | 16-bit | LUT | 0.790 | 121,131 | 1.862 | 7.77 |
| dp6_16b_pwl | 16-bit | PWL | 0.784 | 124,491 | 1.870 | 7.62 |
| **dp2_8b_lut** | 8-bit | LUT | **0.790** | **60,001** | **1.189** | **3.30** |
| dp3_8b_pwl | 8-bit | PWL | 0.783 | 61,220 | 1.152 | 3.22 |
| dp4_4b_pwl | 4-bit | PWL | 0.770 | 38,070 | 0.952 | 1.98 |
| dp5_4b_lut | 4-bit | LUT | 0.757 | 36,021 | 0.912 | 1.92 |
| lstm_8b_lut | 8-bit | LUT | 0.782 | 69,256 | 1.093 | 3.07 |

AUROC is on PhysioNet-2012 in-hospital mortality (n = 600 test patients). The
4-bit points are cheaper but unstable. On the UCI-HAR benchmark they collapse
under post-training quantization. Full tables are in
[`hardware/reports/ppa.csv`](hardware/reports/ppa.csv) and
[`algorithm/results/`](algorithm/results/).

## Repository layout

```
algorithm/   PyTorch training, fixed-point reference model, accuracy statistics
rtl/src/     cfc_cell.v, lstm_cell.v, fixed-point spec headers, generated tops
rtl/tb/      bit-exact testbenches + reference vectors per design point
hardware/    OpenLane 2 configs per design point; extracted PPA/power reports
scripts/     verification, OpenLane, gate-level power, PPA scraping, plotting
docs/        environment/version record, analysis notes, figures
```

## How to run

Tested on Ubuntu 24.04 (WSL2). Tool versions are recorded in
[`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).

```bash
# 1. Python side: train, quantize, export bit-exact reference vectors
python -m venv ~/cfc-env && source ~/cfc-env/bin/activate
pip install torch ncps numpy pandas matplotlib
python algorithm/train.py
python algorithm/quantize_sweep.py
python algorithm/export_reference.py && python scripts/gen_tops.py

# 2. Bit-exact RTL verification (Icarus Verilog), all design points
scripts/run_verif.sh

# 3. RTL -> GDSII with OpenLane 2 (run inside its nix-shell)
scripts/run_openlane.sh dp2_8b_lut
scripts/collect_runs.sh

# 4. Activity-driven power: gate-level sim -> VCD -> OpenSTA
NSEQ_TOTAL=16 scripts/run_gl_power_multi.sh
python scripts/summarize_power_multi.py

# 5. Collect PPA and plot
python scripts/scrape_ppa.py && python scripts/plot_pareto.py
```

Datasets are not redistributed here. Before running the Python side, download
them into `algorithm/data/`:
[PhysioNet/CinC Challenge 2012](https://physionet.org/content/challenge-2012/)
`set-a/` and `Outcomes-a.txt`, and the
[UCI-HAR dataset](https://archive.ics.uci.edu/dataset/240) as
`algorithm/data/UCI HAR Dataset/`. OpenLane run directories, GDS/DEF files
and VCDs are not committed. They are regenerated by the flow.

"Signed-off" here means clean DRC/LVS and timing in an open-source flow. It is
not foundry signoff, and no silicon has been fabricated.

## Author

Dhanishta Nathan
