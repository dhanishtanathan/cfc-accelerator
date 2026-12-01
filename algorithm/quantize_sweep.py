"""
quantize_sweep.py — Phase 2: accuracy cost of every approximation, BEFORE any RTL.

Loads the Phase-1 float model, evaluates the float baseline and each frozen
fixed-point design point on the held-out test set, and writes:
    results/phase2_sweep.csv      accuracy/AUROC per design point
    results/phase2_sweep.json     same, machine-readable + frozen point list
    results/phase2_sweep.png      AUROC & balanced-acc vs design point

The arithmetic is a batched mirror of fixedpoint.py (verified equal to the
per-sample reference at the bottom of this file), so the accuracy numbers here
are exactly what the RTL will reproduce.
"""

import os
import json
import csv
import numpy as np

import cfc_common as C
import fixedpoint as fx

np.random.seed(C.SEED)


# ---- batched fixed-point ops (identical semantics to fixedpoint.mac etc.) ----
def bmac(W_int, X_int, b_int, cfg):
    """X_int [in, B] -> [out, B]."""
    acc = W_int.astype(np.int64) @ X_int.astype(np.int64)      # 2F frac
    acc = acc + (b_int.astype(np.int64) << cfg.F)[:, None]
    pre = fx._round_shift(acc, cfg.F)
    fx._sat_count("mac", pre, cfg.qmin, cfg.qmax)
    return np.clip(pre, cfg.qmin, cfg.qmax).astype(np.int64)


def brun(Wq, X_int, cfg, luts, ts_codes=None):
    """X_int [B, T, F] -> logits [B].
    ts_codes: optional [B, T] per-step log-domain Δt codes (default Δt=1)."""
    B, T, _ = X_int.shape
    H = Wq["hidden_size"]
    h = np.zeros((H, B), dtype=np.int64)
    for t in range(T):
        xin = np.concatenate([X_int[:, t, :].T, h], axis=0)     # [F+H, B]
        ff1 = fx.apply_tanh(bmac(Wq["W1"], xin, Wq["b1"], cfg), cfg, luts)
        ff2 = fx.apply_tanh(bmac(Wq["W2"], xin, Wq["b2"], cfg), cfg, luts)
        ta = bmac(Wq["Wa"], xin, Wq["ba"], cfg)
        tb = bmac(Wq["Wb"], xin, Wq["bb"], cfg)
        code = fx.TS_ONE if ts_codes is None else ts_codes[:, t]
        ta_dt = fx.ts_scale(ta, code)                 # M1: broadcasts over rows
        fx._sat_count("gate_add", ta_dt + tb, cfg.qmin, cfg.qmax)
        ti = fx.apply_sigmoid(np.clip(ta_dt + tb, cfg.qmin, cfg.qmax).astype(np.int64), cfg, luts)
        blend = (ff1 << cfg.F) + ti * (ff2 - ff1)   # M2 form, integer-identical
        hb = fx._round_shift(blend, cfg.F)
        fx._sat_count("blend", hb, cfg.qmin, cfg.qmax)
        h = np.clip(hb, cfg.qmin, cfg.qmax).astype(np.int64)
    logit = bmac(Wq["Wo"], h, Wq["bo"], cfg)                    # [1, B]
    return logit[0]


def auroc(y, s):
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    npos = y.sum(); nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def metrics(y, logit):
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
    pred = (logit >= 0).astype(np.int64)
    acc = float((pred == y).mean())
    tpr = float((pred[y == 1] == 1).mean()); tnr = float((pred[y == 0] == 0).mean())
    return {"auroc": auroc(y, logit.astype(np.float64)),
            "balanced_accuracy": 0.5 * (tpr + tnr), "accuracy": acc}


def main():
    Wf = dict(np.load(os.path.join(C.MODELS_DIR, "cfc_baseline_weights.npz")))
    ds = C.load_dataset()
    Xf = ds["x_test"].numpy().astype(np.float64)   # [B, T, F]
    y = ds["y_test"].numpy().astype(np.int64)

    rows = []

    # float baseline (exact) via the NumPy reference
    fl = np.array([C.run_sequence(Wf, Xf[i])[1] for i in range(len(Xf))])
    m = metrics(y, fl)
    rows.append({"design_point": "float32_exact", "W": 32, "F": "-", "nonlin": "exact",
                 "lut_bits": "-", **m})
    print(f"float32_exact           AUROC={m['auroc']:.4f}  bal_acc={m['balanced_accuracy']:.4f}")

    for cfg in fx.DESIGN_POINTS():
        Wq = fx.quantize_weights(Wf, cfg)
        luts = fx.make_luts(cfg)
        X_int = fx.to_fixed(Xf, cfg)
        logit = brun(Wq, X_int, cfg, luts).astype(np.float64)
        m = metrics(y, logit)
        rows.append({"design_point": cfg.name, "W": cfg.W, "F": cfg.F,
                     "nonlin": cfg.nonlin, "lut_bits": cfg.lut_bits if cfg.nonlin == "lut" else "-",
                     **m})
        print(f"{cfg.name:22s}  AUROC={m['auroc']:.4f}  bal_acc={m['balanced_accuracy']:.4f}  "
              f"acc={m['accuracy']:.4f}")

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "phase2_sweep.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    with open(os.path.join(C.RESULTS_DIR, "phase2_sweep.json"), "w") as f:
        json.dump({"rows": rows,
                   "frozen_design_points": [c.name for c in fx.DESIGN_POINTS()]}, f, indent=2)

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["design_point"] for r in rows]
    au = [r["auroc"] for r in rows]; ba = [r["balanced_accuracy"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(names))
    ax.plot(x, au, "o-", label="AUROC", lw=2)
    ax.plot(x, ba, "s--", label="balanced accuracy", lw=2)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("test metric"); ax.set_ylim(0.45, 0.85)
    ax.axhline(rows[0]["auroc"], color="gray", ls=":", lw=1, label="float AUROC")
    ax.grid(alpha=0.3); ax.legend(); ax.set_title("Phase 2: accuracy vs quantization design point")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS_DIR, "phase2_sweep.png"), dpi=130)
    print(f"\nWrote results/phase2_sweep.{{csv,json,png}}")

    # sanity: batched == per-sample reference on 8 samples of the anchor point
    cfg = fx.DESIGN_POINTS()[0]; Wq = fx.quantize_weights(Wf, cfg); luts = fx.make_luts(cfg)
    Xi = fx.to_fixed(Xf[:8], cfg)
    ref = np.array([fx.fx_run_sequence(Wq, Xi[i], cfg, luts)[1] for i in range(8)])
    bat = brun(Wq, Xi, cfg, luts)
    assert np.array_equal(ref, bat), "batched != per-sample reference!"
    print("batched == per-sample reference: OK")


if __name__ == "__main__":
    main()
