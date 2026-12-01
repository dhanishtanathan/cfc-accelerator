"""
cfc_common.py — shared definitions for the CfC hardware-accelerator project.

Single source of truth for:
  * PhysioNet Challenge-2012 preprocessing (set-a, in-hospital mortality).
  * The *hardware-shaped* CfC model: backbone-free `default`-mode cell whose
    per-timestep math is exactly the MAC + gating datapath described in
    CLAUDE.md section 5.
  * A dependency-light NumPy reference of that same per-timestep cell, used by
    the Phase-2 quant sweep, the Phase-2 reference-vector export and (indirectly)
    the Phase-4 RTL testbench.

Design decision (locked): the trained model uses `backbone_layers=0` and a small
hidden size so the RTL implements the true CfC cell — four linear projections
(ff1, ff2, time_a, time_b) feeding tanh/sigmoid gating — with no MLP backbone to
hide the datapath. This keeps the silicon = the algorithm.
"""

from __future__ import annotations

import os
import glob
import numpy as np
import torch
import torch.nn as nn

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
SET_A_DIR = os.path.join(DATA_DIR, "set-a")
OUTCOMES = os.path.join(DATA_DIR, "Outcomes-a.txt")
CACHE = os.path.join(DATA_DIR, "physionet2012_cache.npz")
RESULTS_DIR = os.path.join(HERE, "results")
MODELS_DIR = os.path.join(HERE, "models")

# ----------------------------------------------------------------------------
# Preprocessing config
# ----------------------------------------------------------------------------
# Twelve reliably-measured time-series channels. Each entry is a list of raw
# PhysioNet parameter names; the first one present at a given timestep wins
# (lets invasive BP fall back to non-invasive BP, etc.).
FEATURES = [
    ("HR", ["HR"]),
    ("SysBP", ["SysABP", "NISysABP"]),
    ("DiasBP", ["DiasABP", "NIDiasABP"]),
    ("MAP", ["MAP", "NIMAP"]),
    ("Temp", ["Temp"]),
    ("RespRate", ["RespRate"]),
    ("GCS", ["GCS"]),
    ("Urine", ["Urine"]),
    ("Glucose", ["Glucose"]),
    ("WBC", ["WBC"]),
    ("Creatinine", ["Creatinine"]),
    ("HCO3", ["HCO3"]),
]
FEATURE_NAMES = [f[0] for f in FEATURES]
N_FEATURES = len(FEATURES)      # 12
N_STEPS = 48                    # hourly buckets over the 48 h record
SEED = 1234


# ----------------------------------------------------------------------------
# Raw-record parsing
# ----------------------------------------------------------------------------
def _parse_record(path):
    """Return {param_name: [(minutes, value), ...]} for one set-a .txt file."""
    series = {}
    with open(path, "r") as fh:
        next(fh)  # header: Time,Parameter,Value
        for line in fh:
            line = line.strip()
            if not line:
                continue
            t, param, val = line.split(",")
            if param in ("RecordID", "Age", "Gender", "Height", "ICUType", "Weight"):
                continue
            try:
                v = float(val)
            except ValueError:
                continue
            if v < 0:  # PhysioNet uses -1 for "not recorded"
                continue
            hh, mm = t.split(":")
            minutes = int(hh) * 60 + int(mm)
            series.setdefault(param, []).append((minutes, v))
    return series


def _record_to_grid(series):
    """Bucketize one record into an (N_STEPS, N_FEATURES) grid with NaN = missing.

    Values in the same hour are mean-aggregated; then forward-filled in time.
    """
    grid = np.full((N_STEPS, N_FEATURES), np.nan, dtype=np.float64)
    counts = np.zeros((N_STEPS, N_FEATURES), dtype=np.int64)
    for fi, (_, raw_names) in enumerate(FEATURES):
        for raw in raw_names:
            if raw not in series:
                continue
            for minutes, v in series[raw]:
                step = min(minutes // 60, N_STEPS - 1)
                if np.isnan(grid[step, fi]):
                    grid[step, fi] = v
                    counts[step, fi] = 1
                else:
                    grid[step, fi] += v
                    counts[step, fi] += 1
            break  # first available raw name for this feature wins
    with np.errstate(invalid="ignore"):
        grid = np.where(counts > 0, grid / np.maximum(counts, 1), np.nan)
    # forward-fill in time
    for fi in range(N_FEATURES):
        last = np.nan
        for s in range(N_STEPS):
            if np.isnan(grid[s, fi]):
                grid[s, fi] = last
            else:
                last = grid[s, fi]
    return grid


def _load_labels():
    labels = {}
    with open(OUTCOMES, "r") as fh:
        next(fh)
        for line in fh:
            parts = line.strip().split(",")
            if len(parts) < 6:
                continue
            labels[parts[0]] = int(parts[5])  # In-hospital_death
    return labels


def build_cache(force=False):
    """Parse all set-a records once, save an (X, y, ids) npz cache."""
    if os.path.exists(CACHE) and not force:
        return
    labels = _load_labels()
    files = sorted(glob.glob(os.path.join(SET_A_DIR, "*.txt")))
    X, y, ids = [], [], []
    for path in files:
        rid = os.path.splitext(os.path.basename(path))[0]
        if rid not in labels:
            continue
        grid = _record_to_grid(_parse_record(path))
        X.append(grid.astype(np.float32))
        y.append(labels[rid])
        ids.append(int(rid))
    X = np.stack(X)          # [N, T, F], NaN where never observed
    y = np.array(y, dtype=np.int64)
    ids = np.array(ids, dtype=np.int64)
    np.savez_compressed(CACHE, X=X, y=y, ids=ids)


# ----------------------------------------------------------------------------
# Dataset assembly (deterministic split + normalization)
# ----------------------------------------------------------------------------
def load_dataset(val_frac=0.15, test_frac=0.15):
    """Return dict of tensors + normalization stats. Deterministic split."""
    build_cache()
    d = np.load(CACHE)
    X, y = d["X"].astype(np.float64), d["y"]
    n = len(y)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    test_idx = perm[:n_test]
    val_idx = perm[n_test:n_test + n_val]
    train_idx = perm[n_test + n_val:]

    # per-feature mean/std over observed train values
    tr = X[train_idx]
    mean = np.nanmean(tr.reshape(-1, N_FEATURES), axis=0)
    std = np.nanstd(tr.reshape(-1, N_FEATURES), axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    def norm(a):
        a = (a - mean) / std
        return np.nan_to_num(a, nan=0.0).astype(np.float32)  # remaining NaN -> mean

    out = {
        "x_train": torch.tensor(norm(X[train_idx])),
        "y_train": torch.tensor(y[train_idx], dtype=torch.float32),
        "x_val": torch.tensor(norm(X[val_idx])),
        "y_val": torch.tensor(y[val_idx], dtype=torch.float32),
        "x_test": torch.tensor(norm(X[test_idx])),
        "y_test": torch.tensor(y[test_idx], dtype=torch.float32),
        "mean": mean, "std": std,
        "pos_weight": float((y[train_idx] == 0).sum() / max((y[train_idx] == 1).sum(), 1)),
    }
    return out


# ----------------------------------------------------------------------------
# Hardware-shaped CfC model
# ----------------------------------------------------------------------------
class CfCClassifier(nn.Module):
    """Backbone-free CfC (default mode) + linear readout on the final state."""

    def __init__(self, input_size=N_FEATURES, hidden_size=16):
        super().__init__()
        from ncps.torch import CfC
        self.hidden_size = hidden_size
        self.rnn = CfC(
            input_size,
            hidden_size,
            mode="default",
            backbone_layers=0,       # <-- no MLP backbone: pure MAC + gating cell
            batch_first=True,
            return_sequences=False,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x, timespans=None):
        h_last, _ = self.rnn(x, timespans=timespans)
        return self.head(h_last).squeeze(-1)


def extract_weights(model: CfCClassifier):
    """Pull the backbone-free CfC cell weights into plain NumPy dict.

    Keys map onto the CLAUDE.md section-5 datapath:
      W1/b1 -> ff1 (tanh), W2/b2 -> ff2 (tanh),
      Wa/ba -> time_a, Wb/bb -> time_b (sigmoid(t_a*ts + t_b)),
      Wo/bo -> classifier readout.
    Linear layout is x = concat([input, hidden]); weight shape [out, in].
    """
    cell = model.rnn.rnn_cell
    w = lambda layer: layer.weight.detach().cpu().numpy().astype(np.float64)
    b = lambda layer: layer.bias.detach().cpu().numpy().astype(np.float64)
    return {
        "W1": w(cell.ff1), "b1": b(cell.ff1),
        "W2": w(cell.ff2), "b2": b(cell.ff2),
        "Wa": w(cell.time_a), "ba": b(cell.time_a),
        "Wb": w(cell.time_b), "bb": b(cell.time_b),
        "Wo": w(model.head), "bo": b(model.head),
        "hidden_size": model.hidden_size,
        "input_size": model.rnn.rnn_cell.input_size,
    }


# ----------------------------------------------------------------------------
# NumPy reference of the per-timestep cell (float; quant hooks added in Phase 2)
# ----------------------------------------------------------------------------
def cell_step(W, x_t, h_prev, ts=1.0, act=None):
    """One CfC timestep in NumPy. `act` bundles nonlinearity impls (Phase 2)."""
    if act is None:
        act = dict(tanh=np.tanh, sigmoid=lambda z: 1.0 / (1.0 + np.exp(-z)))
    xin = np.concatenate([x_t, h_prev])
    ff1 = act["tanh"](W["W1"] @ xin + W["b1"])
    ff2 = act["tanh"](W["W2"] @ xin + W["b2"])
    t_a = W["Wa"] @ xin + W["ba"]
    t_b = W["Wb"] @ xin + W["bb"]
    t_interp = act["sigmoid"](t_a * ts + t_b)
    h_new = ff1 * (1.0 - t_interp) + t_interp * ff2
    return h_new


def run_sequence(W, x_seq, act=None):
    """Run the cell over one sequence [T, F]; return final hidden state + logit."""
    h = np.zeros(W["hidden_size"], dtype=np.float64)
    for t in range(x_seq.shape[0]):
        h = cell_step(W, x_seq[t], h, ts=1.0, act=act)
    logit = W["Wo"] @ h + W["bo"]
    return h, float(logit[0])
