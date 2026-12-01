# M1 / R5-1 — What the Δt operand actually buys

Scripts: `algorithm/irregular_dt.py`, `algorithm/dt_discriminating.py`.
Results: `algorithm/results/irregular_dt.json`, `results/dt_discriminating.json`.

This is the item CHANGES.md called the highest priority in the project (B1):
the committed RTL had no `ts` port, so the paper's closed-form motivation
described hardware that was not in the GDS. The port now exists and is
verified. This document records what it does and does **not** buy, because the
honest answer is narrower than the original framing.

## 1. The port is real and bit-exact

`ts_code[4:0]` = `{k[2:0], m1, m0}` encodes `Δt = m0·2^−k + m1·2^−(k+1)`.
`ta·Δt` is evaluated as two arithmetic shift-adds — **no multiplier**. Code
`0b00001` is Δt = 1.0 exactly (`ta >>> 0`), so uniform-sampling behavior is
bit-identical to the previous Δt-free cell and every frozen reference vector
stays valid.

`scripts/run_verif.sh` now includes a non-constant-Δt phase: 16 sequences × 48
steps with a per-step Δt code stream, plus per-vector codes on all 64
single-step vectors, at all six CfC design points. All bit-exact. The
post-layout netlist is bit-exact on real sequences too (`PASS GL`).

Finding a real bug en route: assigning the shift result through a ternary with
an unsigned literal arm silently made `>>>` a **logical** shift. The Δt=1
vectors could never have caught it; only the non-constant-Δt stream did.

## 2. On the real benchmarks, Δt buys nothing

Irregular-sampled PhysioNet (24 of 48 hourly steps kept, seeded per-sequence
pattern, real gaps fed as Δt), test AUROC over 5 seeds:

| Model | mean ± std |
|---|---|
| CfC **with** Δt | 0.7945 ± 0.0035 |
| CfC **Δt-blind** (Δt frozen at its mean) | 0.7944 ± 0.0038 |
| LSTM, Δt-blind | 0.7762 ± 0.0089 |
| LSTM, Δt as an input feature | 0.7845 ± 0.0113 |

The Δt-aware and Δt-blind CfC are indistinguishable. In-hospital mortality
depends on *which* measurements occurred, not on the gaps between them, so a
model can ignore Δt at no cost. **The CfC-vs-LSTM gap here is a
cell-architecture effect, not a Δt effect,** and must be reported that way.
Neither headline benchmark exercises the property.

## 3. On a task where Δt is required, it works — and so does an LSTM given Δt

`dt_discriminating.py` builds a decay race: two opposing pulses, and the label
is which one survives `exp(−λ·elapsed)`. Elapsed time is the sum of random
gaps *after* each pulse, which the observed values and positions do not
reveal, so a Δt-blind model is information-limited **by construction**. The
blind ceiling was computed analytically (0.73 at λ=0.2) *before* any training
— an earlier many-pulse version of this task was discarded because its blind
ceiling was 0.98, i.e. it was not discriminating at all.

| Model | test AUROC (5 seeds) |
|---|---|
| CfC **with** Δt | **0.9984 ± 0.0006** |
| CfC Δt-blind | 0.8231 ± 0.0003 |
| LSTM Δt-blind | 0.8217 ± 0.0003 |
| LSTM, Δt as an input feature | **0.9962 ± 0.0006** |

Δt information is worth ~0.18 AUROC here. But `lstm_dtfeat` gets essentially
all of it. **"Only a CfC can consume Δt" is false and must not be claimed.**

## 4. So the contribution is cost, not capability

At equal task performance, the two ways to consume Δt cost:

| | CfC, Δt as time-constant operand (M1) | Any RNN, Δt as an input feature |
|---|---|---|
| Extra input features | 0 | 1 |
| Extra weights (H=16, IN=12) | 0 | 4·H·1 = **64** |
| Extra MAC cycles / timestep | 0 | **64** (3.6 % of 1792) |
| Extra arithmetic | 2 shift-adds + 5-bit port, **no multiplier** | 64 multiply-accumulates |
| Extra storage | 5-bit port | 64 weights × W bits |

The Δt-as-feature route pays 64 extra MACs and 64 extra stored weights per
timestep — in a folded single-MAC datapath, 64 extra cycles per timestep,
forever. The log-domain operand pays two adders and a 5-bit port, once.

**That is the defensible M1 claim: same accuracy, at a fraction of the
recurring datapath cost.** State it that way; do not state it as a capability
only CfC has.

## 5. The hardware realization loses accuracy on this task

The frozen `cfc_dt` model through the **exact integer pipeline** at
dp2_8b_lut with 5-bit log-domain codes: **0.9025**, against 0.9987 in float.
The gap is 8-bit quantization plus the encoding error of the 2-bit mantissa
(≤20 % relative, worst case, on this task's gap distribution). On a task whose
labels turn on small timing differences that error is consequential.

This bounds the M1 proposition honestly: the encoding error is the design
knob, Proposition 1 relates it to hidden-state error, and a wider mantissa
buys accuracy back at the cost of one more shift-add per extra bit. It also
means the log-domain encoding should **not** be presented as free — it is
cheap, and its cost is a measurable accuracy term on timing-critical tasks.
