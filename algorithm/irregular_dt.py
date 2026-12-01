"""
irregular_dt.py — R5-1: the irregular-sampling experiment the Δt port exists for.

Protocol
--------
PhysioNet-2012 mortality, but each patient's 48 hourly steps are subsampled to
a fixed 24 kept steps (seeded, step 0 always kept, per-sequence pattern), so
the inter-sample gap Δt varies 1..N hours within every sequence. Δt is
normalized by /8 h and, for the hardware path, encoded with the 5-bit
log-domain code of fixedpoint.ts_encode (M1).

Models (all H=16, same training protocol as the baseline; 5 seeds; init +
minibatch order varied, split fixed):
  cfc_dt      — CfC with Δt fed to the gate:  ti = σ(ta·Δt + tb)   (the point)
  cfc_blind   — same cell, Δt frozen at its mean (Δt-blind control)
  lstm_blind  — LSTM, no Δt (the conventional recurrent baseline)
  lstm_dtfeat — LSTM with Δt appended as an input feature (the fair
                "you could just give the LSTM the timestamp" baseline)

Hardware row: the frozen-seed cfc_dt model evaluated through the EXACT integer
pipeline (quantize_sweep.brun) at dp2_8b_lut with per-step 5-bit Δt codes —
i.e. what the silicon computes, including the log-domain encoding error that
Proposition 1 bounds.

Outputs: results/irregular_dt.json
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn

import cfc_common as C
import fixedpoint as fx
import quantize_sweep as qs

SEEDS = [1234, 1, 2, 3, 4]
KEEP = 24                    # kept steps out of 48
DT_NORM = 8.0                # hours -> Δt' = Δt/8, inside the code range
EPOCHS = 40
BATCH = 128
LR = 3e-3
HIDDEN = 16


# ---------------------------------------------------------------------------
# data: fixed-count subsampling with real gaps
# ---------------------------------------------------------------------------
def make_irregular(X, seed=20260813):
    """X [B,48,F] -> Xk [B,KEEP,F], dt_hours [B,KEEP] (gap to previous kept)."""
    rng = np.random.default_rng(seed)
    B, T, Fdim = X.shape
    Xk = np.zeros((B, KEEP, Fdim), dtype=X.dtype)
    dt = np.zeros((B, KEEP), dtype=np.float64)
    for b in range(B):
        keep = np.sort(np.concatenate(
            [[0], rng.choice(np.arange(1, T), KEEP - 1, replace=False)]))
        Xk[b] = X[b, keep]
        d = np.diff(keep, prepend=keep[0])
        d[0] = 1.0                                  # first step: nominal 1 h
        dt[b] = d
    return Xk, dt


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------
class CfCDt(nn.Module):
    """Backbone-free CfC cell with an explicit Δt input to the gate."""

    def __init__(self, input_size, hidden_size=HIDDEN, out=1):
        super().__init__()
        n = input_size + hidden_size
        self.ff1 = nn.Linear(n, hidden_size)
        self.ff2 = nn.Linear(n, hidden_size)
        self.ta = nn.Linear(n, hidden_size)
        self.tb = nn.Linear(n, hidden_size)
        self.fc = nn.Linear(hidden_size, out)
        self.hidden_size = hidden_size

    def forward(self, x, dt):                       # x [B,T,F], dt [B,T]
        B, T, _ = x.shape
        h = x.new_zeros(B, self.hidden_size)
        for t in range(T):
            xin = torch.cat([x[:, t, :], h], dim=1)
            ff1 = torch.tanh(self.ff1(xin))
            ff2 = torch.tanh(self.ff2(xin))
            ti = torch.sigmoid(self.ta(xin) * dt[:, t:t + 1] + self.tb(xin))
            h = ff1 + ti * (ff2 - ff1)
        return self.fc(h).squeeze(-1)


class LSTMCls(nn.Module):
    def __init__(self, input_size, hidden_size=HIDDEN, out=1):
        super().__init__()
        self.rnn = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, out)

    def forward(self, x, dt=None):
        y, _ = self.rnn(x)
        return self.fc(y[:, -1, :]).squeeze(-1)


def auroc(y, s):
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    npos = y.sum(); nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def train_model(kind, seed, data, pos_weight):
    torch.manual_seed(seed)
    np.random.seed(seed)
    xtr, dttr, ytr = data["xtr"], data["dttr"], data["ytr"]
    xv, dtv, yv = data["xv"], data["dtv"], data["yv"]
    IN = xtr.shape[-1]
    if kind == "cfc_dt":
        model, use_dt = CfCDt(IN), True
    elif kind == "cfc_blind":
        model, use_dt = CfCDt(IN), False        # dt forced to its global mean
    elif kind == "lstm_blind":
        model, use_dt = LSTMCls(IN), False
    else:                                       # lstm_dtfeat
        model, use_dt = LSTMCls(IN + 1), False
    mean_dt = float(dttr.mean())

    def prep(x, dtm):
        if kind == "lstm_dtfeat":
            return torch.cat([x, dtm.unsqueeze(-1)], dim=-1), dtm
        return x, dtm

    def fwd(m, x, dtm):
        if kind == "cfc_dt":
            return m(x, dtm)
        if kind == "cfc_blind":
            return m(x, torch.full_like(dtm, mean_dt))
        xx, _ = prep(x, dtm)
        return m(xx)

    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
    best_val, best_state = -1.0, None
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(xtr), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(fwd(model, xtr[idx], dttr[idx]), ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            sv = torch.cat([fwd(model, xv[i:i + 512], dtv[i:i + 512])
                            for i in range(0, len(xv), 512)]).numpy()
        v = auroc(yv.numpy(), sv)
        if v > best_val:
            best_val = v
            best_state = {k: p.detach().clone()
                          for k, p in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    xt, dtt, yt = data["xt"], data["dtt"], data["yt"]
    with torch.no_grad():
        st = torch.cat([fwd(model, xt[i:i + 512], dtt[i:i + 512])
                        for i in range(0, len(xt), 512)]).numpy()
    return model, best_val, auroc(yt.numpy(), st)


def extract_cfcdt_weights(model):
    w = lambda l: l.weight.detach().numpy().astype(np.float64)
    b = lambda l: l.bias.detach().numpy().astype(np.float64)
    return {"W1": w(model.ff1), "b1": b(model.ff1),
            "W2": w(model.ff2), "b2": b(model.ff2),
            "Wa": w(model.ta), "ba": b(model.ta),
            "Wb": w(model.tb), "bb": b(model.tb),
            "Wo": w(model.fc), "bo": b(model.fc),
            "hidden_size": model.hidden_size, "input_size": model.ff1.in_features - model.hidden_size}


def main():
    ds = C.load_dataset()
    out = {"protocol": {
        "keep": KEEP, "dt_norm_hours": DT_NORM, "seeds": SEEDS,
        "epochs": EPOCHS,
        "note": ("fixed-count subsampling (24 of 48 hourly steps, seeded "
                 "per-sequence pattern shared by all models/seeds); dt "
                 "normalized by /8h; hardware row uses 5-bit log-domain "
                 "codes through the exact integer pipeline at dp2")},
        "models": {}}

    data = {}
    for split, xk, dk, yk in [("tr", "xtr", "dttr", "ytr"),
                              ("v", "xv", "dtv", "yv"),
                              ("t", "xt", "dtt", "yt")]:
        name = {"tr": "train", "v": "val", "t": "test"}[split]
        X = ds[f"x_{name}"].numpy().astype(np.float64)
        Xk, dth = make_irregular(X, seed=20260813 + ord(split[0]))
        data[xk] = torch.tensor(Xk, dtype=torch.float32)
        data[dk] = torch.tensor(dth / DT_NORM, dtype=torch.float32)
        data[yk] = ds[f"y_{name}"]

    frozen_models = {}
    for kind in ["cfc_dt", "cfc_blind", "lstm_blind", "lstm_dtfeat"]:
        rows = []
        for seed in SEEDS:
            model, val_a, test_a = train_model(kind, seed, data,
                                               ds["pos_weight"])
            rows.append(test_a)
            if seed == SEEDS[0]:
                frozen_models[kind] = model
            print(f"{kind:12s} seed {seed:5d}  val={val_a:.4f} test={test_a:.4f}",
                  flush=True)
        out["models"][kind] = {
            "test_auroc_per_seed": [round(r, 4) for r in rows],
            "mean": round(float(np.mean(rows)), 4),
            "std": round(float(np.std(rows)), 4)}

    # ---- hardware row: exact integer pipeline at dp2 with 5-bit Δt codes ----
    Wf = extract_cfcdt_weights(frozen_models["cfc_dt"])
    np.savez(os.path.join(C.MODELS_DIR, "cfc_irregular_dt_weights.npz"), **Wf)
    cfg = [c for c in fx.DESIGN_POINTS() if c.name == "dp2_8b_lut"][0]
    Wq = fx.quantize_weights(Wf, cfg)
    luts = fx.make_luts(cfg)
    Xt = data["xt"].numpy().astype(np.float64)
    dtt = data["dtt"].numpy().astype(np.float64)          # already /8
    codes = fx.ts_encode(dtt)                             # [B, T]
    logits = qs.brun(Wq, fx.to_fixed(Xt, cfg), cfg, luts,
                     ts_codes=codes.astype(np.int64))
    hw_auroc = auroc(data["yt"].numpy(), logits.astype(np.float64))
    enc = fx.ts_decode(codes)
    out["hardware_dp2_int_pipeline"] = {
        "test_auroc": round(hw_auroc, 4),
        "dt_encoding_max_rel_err": round(float(
            np.max(np.abs(enc - dtt) / np.maximum(dtt, 1e-9))), 4),
        "note": "frozen-seed cfc_dt, exact integer pipeline, log-domain codes"}

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "irregular_dt.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out["models"].items()}, indent=2))
    print("hardware dp2:", out["hardware_dp2_int_pipeline"])
    print("Wrote results/irregular_dt.json")


if __name__ == "__main__":
    main()
