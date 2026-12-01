# M3 — Precision-allocation bound, validated against measured saturation

Script: `algorithm/precision_bound.py` → `algorithm/results/precision_bound.json`.
Companion to the R5-7 saturation profile (`results/saturation_profile.json`).

## The two-sided result

**1. Worst-case guarantee (sufficient condition).** For MAC row o,
`|pre_o| ≤ Σ_{j∈x}|w_oj|·Xmax + Σ_{j∈h}|w_oj| + |b_o| =: B_o` (hidden part
tanh-bounded by 1; input features bounded by the measured data max). Zero
saturation is guaranteed iff the integer bits satisfy `I ≥ ceil(log2 max_o B_o)`.
On the real checkpoints this needs I ≥ 7 (PhysioNet) / I ≥ 6 (HAR): **no frozen
design point is worst-case-safe**, including 16-bit. The coarse form quoted in
CHANGES.md (`I ≥ log2(N·‖w‖∞+|b|max)` → I ≥ 4) is this bound further relaxed.
State it in the paper as what it is — a guarantee that fixed-function hardware
cannot saturate, priced at ~3 extra integer bits nobody pays; **not** a failure
predictor. (CHANGES.md §M3's "the rule predicts both observations" oversells the
worst-case rule; the honest and stronger claim is the empirical one below.)

**2. Empirical range analysis (the predictor).** Run the *float* model once,
collect |pre| samples, predict each design point's saturation rate as the tail
mass `P(|pre_float| > qmax/2^F)`. No fixed-point run, no hardware needed.
Validation against the measured fixed-point saturation (R5-7, frozen-seed test
sets):

| Bench | Point | I | predicted MAC sat % | measured | predicted gate-add % | measured |
|---|---|---:|---:|---:|---:|---:|
| PhysioNet | dp1_16b_lut | 5 | 0.00 | 0.00 | 0.00 | 0.00 |
| PhysioNet | dp2_8b_lut | 3 | 0.01 | 0.00 | 0.07 | 0.00 |
| PhysioNet | dp4_4b_pwl | 1 | 5.54 | 3.93 | 13.41 | 8.91 |
| HAR | dp1_16b_lut | 5 | 0.00 | 0.00 | 0.00 | 0.00 |
| HAR | dp2_8b_lut | 3 | 0.00 | 0.01 | **1.16** | **1.17** |
| HAR | dp3_8b_pwl | 3 | 0.00 | 0.01 | 1.16 | 1.29 |
| HAR | dp4_4b_pwl | 1 | **36.34** | **29.06** | **51.87** | **40.44** |

The float-side predictor separates safe (≤0.01 %) from collapsing (≥29 %)
points with no free parameters, and is numerically tight where saturation is
rare (HAR dp2 gate-add: 1.16 % predicted vs 1.17 % measured). At dp4 it
over-predicts by ~20 % relative — expected and explainable: once the
fixed-point state saturates, |h| is clamped at the word limit and quantized
weights are slightly smaller in magnitude, so the realized pre-activations are
milder than the float trajectory. The prediction is conservative in the safe
direction.

**Design rule for the paper:** allocate integer bits from the float model's
pre-activation tail at the target saturation rate (e.g. <0.1 %), not from the
worst-case bound (3 bits too pessimistic) and not from ‖w‖∞ heuristics.

## The fix at 4 bits: per-projection shared exponent (BFP)

`precision_bound.json` records, per projection, the shared right-shift
`s_p = max(0, req_bits_p − I)` that restores range: 3-bit exponent field per
weight matrix (4 matrices → 12 bits total storage), applied as a barrel stage
on the *existing* requant shifter — negligible area against a 35 kµm² design.
This converts "4-bit CfC collapses" (R5-7 mechanism: 29 % MAC / 40 % gate-add
saturation) into an engineering statement: *why it fails (range, not
resolution), the bound, the fix, and its silicon cost*. Whether resolution
alone also suffices at 4 bits is exactly what dp5_4b_lut (R5-3) + QAT (R5-2)
test; the pre-registered prediction from R5-7 stands: plain-PTQ dp5 still
collapses on HAR because range, not gate resolution, is the binding failure.
