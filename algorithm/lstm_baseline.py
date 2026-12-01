"""
lstm_baseline.py — R1 hardware baseline: LSTM trained on PhysioNet-2012.

One command:  python algorithm/lstm_baseline.py

Trains a single-layer LSTM (H=16) mortality classifier under EXACTLY the same
protocol as the CfC baseline (train.py): same split/normalization
(cfc_common.load_dataset, SEED=1234), same hyperparameters, val-AUROC
checkpoint selection, test evaluated once. With xin=concat(x,h) the LSTM has
the same four [H, IN+H] projections and the same 1873 parameters as the CfC —
the point of R1 is a controlled silicon comparison, and this keeps the
algorithm side controlled too.

Saves models/lstm_baseline.pt + models/lstm_baseline_weights.npz and
results/lstm_baseline.json. Also verifies a NumPy float reference of the cell
against the PyTorch forward pass (prerequisite for the bit-exact flow).
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn

import cfc_common as C
from train import auroc, evaluate  # same metrics as the CfC baseline

torch.manual_seed(C.SEED)
np.random.seed(C.SEED)

HIDDEN = 16
EPOCHS = 60
BATCH = 128
LR = 3e-3


class LSTMClassifier(nn.Module):
    """Single-layer LSTM + linear readout on the final hidden state."""

    def __init__(self, input_size=C.N_FEATURES, hidden_size=HIDDEN):
        super().__init__()
        self.hidden_size = hidden_size
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


def extract_weights(model: LSTMClassifier):
    """LSTM weights -> four [H, IN+H] projections (PyTorch gate order i,f,g,o).

    nn.LSTM stores weight_ih [4H, IN], weight_hh [4H, H], bias_ih + bias_hh.
    Concatenating per gate gives W = [W_ih | W_hh] over xin = concat(x, h) and
    b = b_ih + b_hh — the same layout as the CfC projections.
    """
    H = model.hidden_size
    wih = model.rnn.weight_ih_l0.detach().cpu().numpy().astype(np.float64)
    whh = model.rnn.weight_hh_l0.detach().cpu().numpy().astype(np.float64)
    b = (model.rnn.bias_ih_l0 + model.rnn.bias_hh_l0).detach().cpu().numpy().astype(np.float64)
    gates = {}
    for gi, name in enumerate(["i", "f", "g", "og"]):
        sl = slice(gi * H, (gi + 1) * H)
        key = {"i": ("Wi", "bi"), "f": ("Wf", "bf"),
               "g": ("Wg", "bg"), "og": ("Wog", "bog")}[name]
        gates[key[0]] = np.concatenate([wih[sl], whh[sl]], axis=1)
        gates[key[1]] = b[sl]
    gates["Wo"] = model.head.weight.detach().cpu().numpy().astype(np.float64)
    gates["bo"] = model.head.bias.detach().cpu().numpy().astype(np.float64)
    gates["hidden_size"] = H
    gates["input_size"] = wih.shape[1]
    return gates


def cell_step(W, x_t, h_prev, c_prev):
    """One float LSTM timestep in NumPy (reference for the fixed-point contract)."""
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    xin = np.concatenate([x_t, h_prev])
    iv = sig(W["Wi"] @ xin + W["bi"])
    fv = sig(W["Wf"] @ xin + W["bf"])
    gv = np.tanh(W["Wg"] @ xin + W["bg"])
    ov = sig(W["Wog"] @ xin + W["bog"])
    c_new = fv * c_prev + iv * gv
    h_new = ov * np.tanh(c_new)
    return h_new, c_new


def run_sequence(W, x_seq):
    h = np.zeros(W["hidden_size"], dtype=np.float64)
    c = np.zeros(W["hidden_size"], dtype=np.float64)
    for t in range(x_seq.shape[0]):
        h, c = cell_step(W, x_seq[t], h, c)
    logit = W["Wo"] @ h + W["bo"]
    return h, c, float(logit[0])


def main():
    os.makedirs(C.MODELS_DIR, exist_ok=True)
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    print("Loading PhysioNet 2012 (same split as CfC baseline)...")
    ds = C.load_dataset()

    model = LSTMClassifier(input_size=C.N_FEATURES, hidden_size=HIDDEN)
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
            print(f"  epoch {ep:2d}  val_auroc={val['auroc']:.4f}")

    model.load_state_dict(best_state)
    test = evaluate(model, ds["x_test"], ds["y_test"])
    print(f"\nTEST  auroc={test['auroc']:.4f}  bal_acc={test['balanced_accuracy']:.4f}")

    # ---- verify NumPy reference cell reproduces the PyTorch forward ----
    W = extract_weights(model)
    xt = ds["x_test"].numpy()
    with torch.no_grad():
        torch_logits = model(ds["x_test"][:64]).numpy()
    np_logits = np.array([run_sequence(W, xt[i])[2] for i in range(64)])
    max_diff = float(np.max(np.abs(torch_logits - np_logits)))
    print(f"NumPy-vs-PyTorch max logit diff over 64 samples: {max_diff:.2e}")
    assert max_diff < 1e-3, "NumPy reference cell does not match PyTorch model!"

    torch.save({"state_dict": model.state_dict(),
                "hidden_size": HIDDEN, "input_size": C.N_FEATURES,
                "mean": ds["mean"], "std": ds["std"]},
               os.path.join(C.MODELS_DIR, "lstm_baseline.pt"))
    np.savez(os.path.join(C.MODELS_DIR, "lstm_baseline_weights.npz"), **W)

    metrics = {
        "model": "single-layer LSTM (hardware baseline, R1)",
        "dataset": "PhysioNet Challenge 2012 set-a, in-hospital mortality",
        "hidden_size": HIDDEN, "input_size": C.N_FEATURES, "n_steps": C.N_STEPS,
        "test": test, "best_val_auroc": best_auroc,
        "numpy_ref_max_logit_diff": max_diff,
        "params": int(sum(p.numel() for p in model.parameters())),
        "protocol": "identical to train.py: SEED=1234 split, HIDDEN=16, "
                    "EPOCHS=60, LR=3e-3, val-AUROC checkpoint, test once",
    }
    with open(os.path.join(C.RESULTS_DIR, "lstm_baseline.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Params: {metrics['params']} (CfC baseline: 1873)")
    print("Saved models/lstm_baseline.{pt,_weights.npz} and results/lstm_baseline.json")


if __name__ == "__main__":
    main()
