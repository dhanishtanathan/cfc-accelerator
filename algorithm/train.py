"""
train.py — Phase 1: baseline CfC model on PhysioNet Challenge-2012.

One command:  python algorithm/train.py

Trains the hardware-shaped (backbone-free) CfC classifier for in-hospital
mortality prediction, evaluates on a held-out test split, saves the checkpoint
to algorithm/models/ and a metrics JSON to algorithm/results/. Also verifies
that the NumPy reference cell in cfc_common reproduces the PyTorch forward pass
(a prerequisite for the Phase-2/4 bit-exact flow).
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn

import cfc_common as C

torch.manual_seed(C.SEED)
np.random.seed(C.SEED)

HIDDEN = 16
EPOCHS = 60
BATCH = 128
LR = 3e-3


def auroc(y_true, score):
    """Rank-based AUROC (no sklearn dependency)."""
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    n_pos = y_true.sum(); n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = []
        for i in range(0, len(x), 512):
            logits.append(model(x[i:i + 512]))
        logits = torch.cat(logits).numpy()
    prob = 1.0 / (1.0 + np.exp(-logits))
    yt = y.numpy()
    pred = (prob >= 0.5).astype(np.int64)
    acc = float((pred == yt).mean())
    # balanced accuracy = mean of per-class recall (robust to class imbalance)
    tpr = float((pred[yt == 1] == 1).mean()) if (yt == 1).any() else 0.0
    tnr = float((pred[yt == 0] == 0).mean()) if (yt == 0).any() else 0.0
    return {"accuracy": acc, "balanced_accuracy": 0.5 * (tpr + tnr),
            "auroc": auroc(yt, prob), "pos_rate": float(yt.mean()), "n": int(len(yt))}


def main():
    os.makedirs(C.MODELS_DIR, exist_ok=True)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    print("Loading PhysioNet 2012 (building cache on first run)...")
    ds = C.load_dataset()
    print(f"  train={len(ds['y_train'])}  val={len(ds['y_val'])}  test={len(ds['y_test'])}"
          f"  pos_weight={ds['pos_weight']:.2f}")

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
        if ep % 5 == 0 or ep == EPOCHS - 1:
            print(f"  epoch {ep:2d}  val_auroc={val['auroc']:.4f}  val_acc={val['accuracy']:.4f}")

    model.load_state_dict(best_state)
    test = evaluate(model, ds["x_test"], ds["y_test"])
    print(f"\nTEST  auroc={test['auroc']:.4f}  bal_acc={test['balanced_accuracy']:.4f}  "
          f"acc={test['accuracy']:.4f}  pos_rate={test['pos_rate']:.3f}")

    # ---- verify NumPy reference cell reproduces the PyTorch forward ----
    W = C.extract_weights(model)
    xt = ds["x_test"].numpy()
    with torch.no_grad():
        torch_logits = model(ds["x_test"][:64]).numpy()
    np_logits = np.array([C.run_sequence(W, xt[i])[1] for i in range(64)])
    max_diff = float(np.max(np.abs(torch_logits - np_logits)))
    print(f"NumPy-vs-PyTorch max logit diff over 64 samples: {max_diff:.2e}")
    assert max_diff < 1e-3, "NumPy reference cell does not match PyTorch model!"

    # ---- save checkpoint + metrics ----
    ckpt = os.path.join(C.MODELS_DIR, "cfc_baseline.pt")
    torch.save({"state_dict": model.state_dict(),
                "hidden_size": HIDDEN, "input_size": C.N_FEATURES,
                "mean": ds["mean"], "std": ds["std"]}, ckpt)
    np.savez(os.path.join(C.MODELS_DIR, "cfc_baseline_weights.npz"), **W)

    metrics = {
        "phase": 1, "model": "backbone-free CfC (default mode)",
        "dataset": "PhysioNet Challenge 2012 set-a, in-hospital mortality",
        "hidden_size": HIDDEN, "input_size": C.N_FEATURES, "n_steps": C.N_STEPS,
        "features": C.FEATURE_NAMES,
        "test": test, "best_val_auroc": best_auroc,
        "numpy_ref_max_logit_diff": max_diff,
        "params": int(sum(p.numel() for p in model.parameters())),
    }
    with open(os.path.join(C.RESULTS_DIR, "phase1_baseline.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved checkpoint -> {ckpt}")
    print(f"Saved metrics    -> {os.path.join(C.RESULTS_DIR, 'phase1_baseline.json')}")
    print(f"Params: {metrics['params']}")


if __name__ == "__main__":
    main()
