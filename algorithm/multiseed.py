"""
multiseed.py — retraining variance for the design-point accuracy table.

The Phase-1/2 numbers come from a single training run (SEED=1234). A reviewer's
standard ask is error bars across retraining. This script retrains the SAME
architecture with several seeds and re-runs the full fixed-point sweep for each,
then reports mean +/- std AUROC per design point.

What is held fixed vs. varied
-----------------------------
  * FIXED: the data split and normalization (governed by cfc_common.SEED=1234 in
    load_dataset) — every seed is evaluated on the identical 600-patient test
    set, so the accuracy numbers are comparable and the design-point ordering is
    a like-for-like comparison.
  * VARIED per seed: weight initialization and minibatch order (torch/np global
    RNG), i.e. exactly the optimization/init randomness the error bars should
    capture.

Hardware provenance: the frozen build whose RTL/PPA was measured remains the
SEED=1234 model (models/cfc_baseline_weights.npz). Multi-seed is reported as the
accuracy spread around that representative instance; area is weight-independent
and power depends on weights only weakly (via switching activity), so the PPA is
not re-run per seed. This is stated in the paper.

Output:
    results/multiseed_accuracy.json   per-seed and mean+/-std AUROC per dp
    results/multiseed_accuracy.png    AUROC vs design point, mean+/-std bars
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn

import cfc_common as C
import fixedpoint as fx
import quantize_sweep as qs
from train import auroc, evaluate, HIDDEN, EPOCHS, BATCH, LR

SEEDS = [1234] + list(range(1, 20))   # 20 seeds (R5-11); 1234 first == the frozen build, as a check


def train_one(seed, ds):
    """Train the backbone-free CfC with a given training seed; return float W."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = C.CfCClassifier(input_size=C.N_FEATURES, hidden_size=HIDDEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(ds["pos_weight"]))
    xtr, ytr = ds["x_train"], ds["y_train"]
    best_auroc, best_state = -1.0, None
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(xtr[idx]), ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        val = evaluate(model, ds["x_val"], ds["y_val"])
        if val["auroc"] > best_auroc:
            best_auroc = val["auroc"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return C.extract_weights(model), best_auroc


def sweep_auroc(Wf, ds):
    """AUROC per design point (float + 4 dps) for one weight set."""
    Xf = ds["x_test"].numpy().astype(np.float64)
    y = ds["y_test"].numpy().astype(np.int64)
    row = {}
    fl = np.array([C.run_sequence(Wf, Xf[i])[1] for i in range(len(Xf))])
    row["float32_exact"] = float(qs.auroc(y, fl.astype(np.float64)))
    for cfg in fx.DESIGN_POINTS():
        Wq = fx.quantize_weights(Wf, cfg)
        luts = fx.make_luts(cfg)
        X_int = fx.to_fixed(Xf, cfg)
        logit = qs.brun(Wq, X_int, cfg, luts).astype(np.float64)
        row[cfg.name] = float(qs.auroc(y, logit))
    return row


def main():
    ds = C.load_dataset()
    names = ["float32_exact"] + [c.name for c in fx.DESIGN_POINTS()]
    per_seed = {}
    for s in SEEDS:
        Wf, bva = train_one(s, ds)
        row = sweep_auroc(Wf, ds)
        per_seed[s] = row
        print(f"seed {s:4d}  best_val={bva:.4f}  " +
              "  ".join(f"{k.split('_')[0]}={v:.4f}" for k, v in row.items()))

    summary = {}
    for nm in names:
        vals = np.array([per_seed[s][nm] for s in SEEDS])
        summary[nm] = {
            "mean": float(vals.mean()), "std": float(vals.std(ddof=1)),
            "min": float(vals.min()), "max": float(vals.max()),
            "frozen_seed_1234": float(per_seed[1234][nm]),
            "per_seed": {str(s): float(per_seed[s][nm]) for s in SEEDS},
        }

    print("\nmean +/- std AUROC across %d seeds:" % len(SEEDS))
    for nm in names:
        d = summary[nm]
        print(f"  {nm:16s}  {d['mean']:.4f} +/- {d['std']:.4f}  "
              f"[{d['min']:.4f}, {d['max']:.4f}]  frozen={d['frozen_seed_1234']:.4f}")

    out = {"seeds": SEEDS,
           "held_fixed": "data split + normalization (cfc_common.SEED=1234)",
           "varied": "weight init + minibatch order (per-seed torch/np RNG)",
           "hardware_provenance_seed": 1234,
           "per_seed": {str(s): per_seed[s] for s in SEEDS},
           "summary": summary}
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "multiseed_accuracy.json"), "w") as f:
        json.dump(out, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = np.arange(len(names))
    mean = [summary[nm]["mean"] for nm in names]
    std = [summary[nm]["std"] for nm in names]
    frozen = [summary[nm]["frozen_seed_1234"] for nm in names]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(xs, mean, yerr=std, fmt="o", capsize=5, lw=2, ms=7,
                color="#2ca02c", label=f"mean +/- std over {len(SEEDS)} seeds")
    ax.plot(xs, frozen, "x", ms=10, color="black", label="frozen build (seed 1234)")
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("test AUROC"); ax.set_ylim(0.70, 0.82)
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.set_title(f"Retraining stability of the accuracy ordering ({len(SEEDS)} seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS_DIR, "multiseed_accuracy.png"), dpi=130)
    print("\nWrote results/multiseed_accuracy.json + multiseed_accuracy.png")


if __name__ == "__main__":
    main()
