"""
dt_discriminating.py — R5-1 companion: a task where Δt provably matters.

Why this exists
---------------
irregular_dt.py subsampled PhysioNet into non-uniform timestamps and found
CfC-with-Δt (0.7945) statistically identical to Δt-BLIND CfC (0.7944). The
CfC-vs-LSTM gap on that task is a cell-architecture effect, not a Δt effect:
in-hospital mortality is driven by which measurements occurred, not by the
exact gaps between them, so a model can ignore Δt at no cost. Reporting the
Δt port's benefit from that experiment would be unsupported.

This task isolates the property. Exactly TWO pulses, of independent random
amplitudes, arrive at two random positions in an irregularly-sampled sequence.
A latent state decays continuously between observations:

    z(t) = z(t_prev) * exp(-lambda * dt) + pulse,   label = sign(z_final)

The label therefore depends on each pulse's amplitude weighted by
exp(-lambda * elapsed_time_to_end). Elapsed time is the SUM OF THE GAPS after
that pulse — which is not recoverable from the pulse positions, because the
gaps are random. A Δt-blind model sees identical inputs for sequences with
opposite labels, so it is information-limited by construction; only a model
that consumes real Δt can separate them.

A first attempt with many pulses per sequence was NOT discriminating (Δt-blind
CfC reached 0.997) because amplitude variance swamped the timing signal — that
version is not reported. This one is the corrected design.

Models: same four as irregular_dt.py (cfc_dt, cfc_blind, lstm_blind,
lstm_dtfeat), same training protocol, 5 seeds. Hardware row: the frozen-seed
cfc_dt model through the EXACT integer pipeline at dp2 with 5-bit log-domain
Δt codes — the silicon's answer, including encoding error.

Output: results/dt_discriminating.json
"""

import os
import json
import numpy as np
import torch

import cfc_common as C
import fixedpoint as fx
import quantize_sweep as qs
import irregular_dt as ID

SEEDS = [1234, 1, 2, 3, 4]
T_STEPS = 12
N_TRAIN, N_VAL, N_TEST = 6000, 1500, 3000
LAMBDA = 0.2           # decay per unit time (gaps 1..8 -> lambda*g in [.2,1.6])
LNR = 1.4              # ln(1/r) ~ U[0, LNR]: overlaps lambda*g -> live race
DT_NORM = 8.0          # same normalization as irregular_dt (Δt' = Δt/8)


def make_task(n, seed):
    """Two OPPOSING pulses; the label is which one survives the decay race.

    Pulse 1 has amplitude +a, pulse 2 (later) has amplitude -a*r with
    r ~ exp(U[-ln R, ln R]). At the end, sign(z) = sign of
        exp(-lambda*T1) - r*exp(-lambda*T2)
    i.e. the label flips when lambda*(T1-T2) crosses ln r, where T1/T2 are the
    REAL elapsed times from each pulse to the sequence end — sums of random
    gaps that the observed values and positions do not reveal. A Δt-blind
    model can only use r and the positions (expected gaps), so its accuracy is
    information-limited; a Δt-consuming model can compute the race exactly.

    Returns X [n,T,2] (pulse amplitude, marker), dt [n,T] (gaps), y [n].
    Δt is deliberately NOT an input channel for the CfC models.
    """
    rng = np.random.default_rng(seed)
    gaps = rng.integers(1, 9, size=(n, T_STEPS)).astype(np.float64)
    gaps[:, 0] = 1.0
    pulse = np.zeros((n, T_STEPS))
    mask = np.zeros((n, T_STEPS))
    # pulses at ADJACENT observation steps, so the decay between them is one
    # single hidden gap; r < 1 keeps the race live (r > 1 would let pulse 2
    # win deterministically, needing no timing information).
    p0 = rng.integers(0, T_STEPS - 2, size=n)
    a = rng.uniform(0.5, 1.0, size=n) * rng.choice([-1.0, 1.0], size=n)
    r = np.exp(-rng.uniform(0.0, LNR, size=n))
    rows = np.arange(n)
    pulse[rows, p0] = a
    pulse[rows, p0 + 1] = -a * r
    mask[rows, p0] = 1.0
    mask[rows, p0 + 1] = 1.0
    z = np.zeros(n)
    for t in range(T_STEPS):
        z = z * np.exp(-LAMBDA * gaps[:, t]) + pulse[:, t]
    y = (z > 0).astype(np.float64)
    X = np.stack([pulse, mask], axis=-1)
    return X, gaps, y


def to_torch(X, gaps, y):
    return (torch.tensor(X, dtype=torch.float32),
            torch.tensor(gaps / DT_NORM, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32))


def main():
    data = {}
    for split, n, sd in [("tr", N_TRAIN, 11), ("v", N_VAL, 22),
                         ("t", N_TEST, 33)]:
        X, g, y = make_task(n, 20260813 + sd)
        xt, dt, yt = to_torch(X, g, y)
        data[f"x{split}"], data[f"dt{split}"], data[f"y{split}"] = xt, dt, yt
    # irregular_dt.train_model expects these key names
    data = {"xtr": data["xtr"], "dttr": data["dttr"], "ytr": data["ytr"],
            "xv": data["xv"], "dtv": data["dtv"], "yv": data["yv"],
            "xt": data["xt"], "dtt": data["dtt"], "yt": data["yt"]}
    pos_weight = float((data["ytr"] == 0).sum() / max((data["ytr"] == 1).sum(), 1))

    out = {"task": {
        "name": "irregular exponential-decay accumulation",
        "generator": "z <- z*exp(-lambda*dt) + pulse; label = sign(z_final)",
        "lambda": LAMBDA, "steps": T_STEPS, "dt_hours_range": [1, 8],
        "dt_norm": DT_NORM, "n_train": N_TRAIN, "n_test": N_TEST,
        "note": ("Δt is NOT an input feature for the CfC models — it enters "
                 "only through the cell's time-constant operand. lstm_dtfeat "
                 "receives it as an ordinary input channel, which is the fair "
                 "'just feed the LSTM the timestamp' control."),
        "seeds": SEEDS}, "models": {}}

    frozen = {}
    for kind in ["cfc_dt", "cfc_blind", "lstm_blind", "lstm_dtfeat"]:
        rows = []
        for seed in SEEDS:
            model, val_a, test_a = ID.train_model(kind, seed, data, pos_weight)
            rows.append(test_a)
            if seed == SEEDS[0]:
                frozen[kind] = model
            print(f"{kind:12s} seed {seed:5d}  val={val_a:.4f} "
                  f"test={test_a:.4f}", flush=True)
        out["models"][kind] = {
            "test_auroc_per_seed": [round(r, 4) for r in rows],
            "mean": round(float(np.mean(rows)), 4),
            "std": round(float(np.std(rows)), 4)}

    # ---- hardware row: exact integer pipeline at dp2, 5-bit Δt codes ----
    Wf = ID.extract_cfcdt_weights(frozen["cfc_dt"])
    np.savez(os.path.join(C.MODELS_DIR, "cfc_dtdisc_weights.npz"), **Wf)
    cfg = [c for c in fx.DESIGN_POINTS() if c.name == "dp2_8b_lut"][0]
    Wq = fx.quantize_weights(Wf, cfg)
    luts = fx.make_luts(cfg)
    Xt = data["xt"].numpy().astype(np.float64)
    dtt = data["dtt"].numpy().astype(np.float64)
    codes = fx.ts_encode(dtt).astype(np.int64)
    logits = qs.brun(Wq, fx.to_fixed(Xt, cfg), cfg, luts, ts_codes=codes)
    hw = ID.auroc(data["yt"].numpy().astype(np.int64),
                  logits.astype(np.float64))
    enc = fx.ts_decode(codes)
    out["hardware_dp2_int_pipeline"] = {
        "test_auroc": round(hw, 4),
        "dt_encoding_max_rel_err": round(float(
            np.max(np.abs(enc - dtt) / np.maximum(dtt, 1e-9))), 4),
        "float_cfc_dt_frozen_seed": out["models"]["cfc_dt"][
            "test_auroc_per_seed"][0]}

    with open(os.path.join(C.RESULTS_DIR, "dt_discriminating.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\n" + json.dumps(out["models"], indent=2))
    print("hardware dp2:", out["hardware_dp2_int_pipeline"])
    print("Wrote results/dt_discriminating.json")


if __name__ == "__main__":
    main()
