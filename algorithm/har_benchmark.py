"""
har_benchmark.py — R2: the full second-benchmark run in one command.

For each of the 5 seeds (same protocol as multiseed.py — split/normalization
FIXED, init + minibatch order varied): train the hardware-shaped CfC (H=16,
backbone-free) on UCI-HAR raw inertial signals, then re-run the fixed-point
sweep (float + all 4 frozen design points) on the held-out subject-wise test
set. Seed 1234 is the "frozen" HAR instance (weights saved for
reproducibility).

The design points are the ONES FROZEN IN PHASE 2 — nothing is re-tuned for
HAR. This is deliberately a transfer test of the precision x nonlinearity
conclusions, not a new design-space exploration.

Outputs:
    results/har_benchmark.json    per-seed + mean+/-std metrics per design point
    results/har_benchmark.png     balanced accuracy vs design point, error bars
    models/har_cfc_weights.npz    frozen-seed float weights
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn

import cfc_common as C
import fixedpoint as fx
import quantize_sweep as qs
import har_common as HC

SEEDS = [1234] + list(range(1, 20))   # 20 seeds (R5-11)
HIDDEN = 16
EPOCHS = int(os.environ.get("HAR_EPOCHS", 30))
BATCH = 64
LR = 3e-3


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = []
        for i in range(0, len(x), 512):
            logits.append(model(x[i:i + 512]))
        logits = torch.cat(logits).numpy()
    return HC.multiclass_metrics(y.numpy(), logits)


def train_one(seed, ds):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = HC.HARCfC(input_size=HC.N_HAR_FEATURES, hidden_size=HIDDEN)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss()
    xtr, ytr = ds["x_train"], ds["y_train"]
    best_bal, best_state = -1.0, None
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
        if val["balanced_accuracy"] > best_bal:
            best_bal = val["balanced_accuracy"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return C.extract_weights(model), best_bal


def float_run(Wf, X):
    """Batched float reference (same equations as cfc_common.cell_step)."""
    B, T, _ = X.shape
    H = int(Wf["hidden_size"])
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    h = np.zeros((B, H))
    for t in range(T):
        xin = np.concatenate([X[:, t, :], h], axis=1)
        ff1 = np.tanh(xin @ Wf["W1"].T + Wf["b1"])
        ff2 = np.tanh(xin @ Wf["W2"].T + Wf["b2"])
        ti = sig((xin @ Wf["Wa"].T + Wf["ba"]) + (xin @ Wf["Wb"].T + Wf["bb"]))
        h = ff1 * (1.0 - ti) + ti * ff2
    return h @ Wf["Wo"].T + Wf["bo"]                       # [B, K]


def brun_multi(Wq, X_int, cfg, luts, ts_codes=None):
    """quantize_sweep.brun with a K-way readout: returns int logits [B, K].
    ts_codes: optional [B, T] per-step log-domain Δt codes (default Δt=1)."""
    B, T, _ = X_int.shape
    H = Wq["hidden_size"]
    h = np.zeros((H, B), dtype=np.int64)
    for t in range(T):
        xin = np.concatenate([X_int[:, t, :].T, h], axis=0)
        ff1 = fx.apply_tanh(qs.bmac(Wq["W1"], xin, Wq["b1"], cfg), cfg, luts)
        ff2 = fx.apply_tanh(qs.bmac(Wq["W2"], xin, Wq["b2"], cfg), cfg, luts)
        ta = qs.bmac(Wq["Wa"], xin, Wq["ba"], cfg)
        tb = qs.bmac(Wq["Wb"], xin, Wq["bb"], cfg)
        code = fx.TS_ONE if ts_codes is None else ts_codes[:, t]
        ta_dt = fx.ts_scale(ta, code)                 # M1: broadcasts over rows
        fx._sat_count("gate_add", ta_dt + tb, cfg.qmin, cfg.qmax)
        ti = fx.apply_sigmoid(np.clip(ta_dt + tb, cfg.qmin, cfg.qmax).astype(np.int64),
                              cfg, luts)
        blend = (ff1 << cfg.F) + ti * (ff2 - ff1)   # M2 form, integer-identical
        hb = fx._round_shift(blend, cfg.F)
        fx._sat_count("blend", hb, cfg.qmin, cfg.qmax)
        h = np.clip(hb, cfg.qmin, cfg.qmax).astype(np.int64)
    return qs.bmac(Wq["Wo"], h, Wq["bo"], cfg).T           # [B, K]


def sweep(Wf, ds):
    Xf = ds["x_test"].numpy().astype(np.float64)
    y = ds["y_test"].numpy().astype(np.int64)
    row = {"float32_exact": HC.multiclass_metrics(y, float_run(Wf, Xf))}
    for cfg in fx.DESIGN_POINTS():
        Wq = fx.quantize_weights(Wf, cfg)
        luts = fx.make_luts(cfg)
        logits = brun_multi(Wq, fx.to_fixed(Xf, cfg), cfg, luts).astype(np.float64)
        row[cfg.name] = HC.multiclass_metrics(y, logits)
    return row


def main():
    ds = HC.load_dataset()
    print(f"UCI-HAR: train={len(ds['y_train'])} val={len(ds['y_val'])} "
          f"test={len(ds['y_test'])}  (subject-wise; val subjects {ds['val_subjects']})")
    names = ["float32_exact"] + [c.name for c in fx.DESIGN_POINTS()]
    per_seed = {}
    for s in SEEDS:
        Wf, bval = train_one(s, ds)
        per_seed[s] = sweep(Wf, ds)
        if s == 1234:
            np.savez(os.path.join(C.MODELS_DIR, "har_cfc_weights.npz"), **Wf)
        print(f"seed {s:4d}  best_val_bal={bval:.4f}  " +
              "  ".join(f"{nm.split('_')[0]}={per_seed[s][nm]['balanced_accuracy']:.4f}"
                        for nm in names))

    summary = {}
    for nm in names:
        summary[nm] = {}
        for met in ["accuracy", "balanced_accuracy", "macro_f1"]:
            vals = np.array([per_seed[s][nm][met] for s in SEEDS])
            summary[nm][met] = {
                "mean": float(vals.mean()), "std": float(vals.std(ddof=1)),
                "min": float(vals.min()), "max": float(vals.max()),
                "frozen_seed_1234": float(per_seed[1234][nm][met]),
            }

    print("\nbalanced accuracy, mean +/- std across %d seeds:" % len(SEEDS))
    for nm in names:
        d = summary[nm]["balanced_accuracy"]
        print(f"  {nm:16s}  {d['mean']:.4f} +/- {d['std']:.4f}  "
              f"[{d['min']:.4f}, {d['max']:.4f}]")

    out = {"dataset": "UCI-HAR raw inertial signals (9ch, stride-2 -> 64 steps)",
           "split": "official subject-wise train/test; val = 4 train subjects",
           "seeds": SEEDS, "epochs": EPOCHS,
           "held_fixed": "split + normalization", "varied": "init + minibatch order",
           "per_seed": {str(s): per_seed[s] for s in SEEDS},
           "summary": summary}
    with open(os.path.join(C.RESULTS_DIR, "har_benchmark.json"), "w") as f:
        json.dump(out, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = np.arange(len(names))
    mean = [summary[nm]["balanced_accuracy"]["mean"] for nm in names]
    std = [summary[nm]["balanced_accuracy"]["std"] for nm in names]
    frozen = [summary[nm]["balanced_accuracy"]["frozen_seed_1234"] for nm in names]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(xs, mean, yerr=std, fmt="o", capsize=5, lw=2, ms=7,
                color="#1f77b4", label=f"mean +/- std over {len(SEEDS)} seeds")
    ax.plot(xs, frozen, "x", ms=10, color="black", label="frozen HAR run (seed 1234)")
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("test balanced accuracy (macro recall)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.set_title(f"UCI-HAR: quantization design points ({len(SEEDS)} seeds)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS_DIR, "har_benchmark.png"), dpi=130)
    print("\nWrote results/har_benchmark.json + har_benchmark.png")


if __name__ == "__main__":
    main()
