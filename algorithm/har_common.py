"""
har_common.py — R2 second benchmark: UCI-HAR (smartphone human activity
recognition), raw inertial signals.

Why this dataset (CLAUDE.md section 15, R2): HAR is the standard second CfC
benchmark (used in the CfC Nature-MI paper's application family), it is
irregular real-world sensor data — the motivating use case for liquid
networks at the edge — and a small CfC works on it. The precision x
nonlinearity conclusions from PhysioNet are re-tested here on a completely
different modality (50 Hz IMU vs hourly ICU labs) and task type (6-class
classification vs binary risk).

Data: UCI ML repository #240 "Human Activity Recognition Using Smartphones"
(Anguita et al., 2013), raw "Inertial Signals": 9 channels (body_acc xyz,
body_gyro xyz, total_acc xyz) x 128 samples @ 50 Hz per window; 6 activities.
Train/test split is the official SUBJECT-WISE split (21 vs 9 subjects), so
test subjects are never seen in training. Validation is split off the
training subjects (also subject-wise) for checkpoint selection.

The model is the same hardware-shaped, backbone-free CfC cell (H=16) — only
IN changes (9 vs 12) and the readout is 6-way. The fixed-point contract
(fixedpoint.py) is width-generic, so NO new RTL and NO new OpenLane runs are
needed: this benchmark re-tests the accuracy axis only.

Windows are downsampled by 2 (stride 2 -> T=64 @ 25 Hz) to keep CPU training
fast; 25 Hz is ample for locomotion activities.
"""

from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn

import cfc_common as C

HAR_DIR = os.path.join(C.DATA_DIR, "UCI HAR Dataset")
HAR_CACHE = os.path.join(C.DATA_DIR, "uci_har_cache.npz")

CHANNELS = ["body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z"]
N_HAR_FEATURES = len(CHANNELS)          # 9
N_HAR_STEPS = 64                        # 128 raw samples, stride-2 downsample
N_CLASSES = 6
ACTIVITIES = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
              "SITTING", "STANDING", "LAYING"]
N_VAL_SUBJECTS = 4                      # subject-wise val split off the train set


def _load_split(split):
    sig_dir = os.path.join(HAR_DIR, split, "Inertial Signals")
    xs = [np.loadtxt(os.path.join(sig_dir, f"{ch}_{split}.txt"))
          for ch in CHANNELS]
    X = np.stack(xs, axis=-1)                        # [N, 128, 9]
    y = np.loadtxt(os.path.join(HAR_DIR, split, f"y_{split}.txt"), dtype=np.int64) - 1
    subj = np.loadtxt(os.path.join(HAR_DIR, split, f"subject_{split}.txt"), dtype=np.int64)
    return X[:, ::2, :], y, subj                     # stride-2 -> [N, 64, 9]


def build_cache(force=False):
    if os.path.exists(HAR_CACHE) and not force:
        return
    Xtr, ytr, str_ = _load_split("train")
    Xte, yte, ste = _load_split("test")
    np.savez_compressed(HAR_CACHE, Xtr=Xtr, ytr=ytr, subj_tr=str_,
                        Xte=Xte, yte=yte, subj_te=ste)


def load_dataset():
    """Deterministic subject-wise train/val/test; normalization from train only."""
    build_cache()
    d = np.load(HAR_CACHE)
    Xtr, ytr, subj = d["Xtr"], d["ytr"], d["subj_tr"]
    Xte, yte = d["Xte"], d["yte"]

    rng = np.random.default_rng(C.SEED)
    subjects = np.unique(subj)
    val_subj = rng.choice(subjects, size=N_VAL_SUBJECTS, replace=False)
    val_mask = np.isin(subj, val_subj)

    Xv, yv = Xtr[val_mask], ytr[val_mask]
    Xt, yt = Xtr[~val_mask], ytr[~val_mask]

    mean = Xt.reshape(-1, N_HAR_FEATURES).mean(axis=0)
    std = Xt.reshape(-1, N_HAR_FEATURES).std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    norm = lambda a: ((a - mean) / std).astype(np.float32)

    return {
        "x_train": torch.tensor(norm(Xt)), "y_train": torch.tensor(yt),
        "x_val": torch.tensor(norm(Xv)), "y_val": torch.tensor(yv),
        "x_test": torch.tensor(norm(Xte)), "y_test": torch.tensor(yte),
        "mean": mean, "std": std, "val_subjects": val_subj.tolist(),
    }


class HARCfC(nn.Module):
    """Same backbone-free CfC cell as CfCClassifier; 6-way readout.

    Keeps the .rnn / .head / .hidden_size attribute names so
    cfc_common.extract_weights() works unchanged (Wo becomes [6, H]).
    """

    def __init__(self, input_size=N_HAR_FEATURES, hidden_size=16,
                 n_classes=N_CLASSES):
        super().__init__()
        from ncps.torch import CfC
        self.hidden_size = hidden_size
        self.rnn = CfC(input_size, hidden_size, mode="default",
                       backbone_layers=0, batch_first=True,
                       return_sequences=False)
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x):
        h_last, _ = self.rnn(x)
        return self.head(h_last)


def multiclass_metrics(y, logits):
    """accuracy, balanced accuracy (macro recall), macro-F1 from logits [B, K]."""
    pred = np.argmax(logits, axis=1)
    acc = float((pred == y).mean())
    recalls, f1s = [], []
    for k in range(N_CLASSES):
        tp = float(((pred == k) & (y == k)).sum())
        fp = float(((pred == k) & (y != k)).sum())
        fn = float(((pred != k) & (y == k)).sum())
        rec = tp / max(tp + fn, 1.0)
        prec = tp / max(tp + fp, 1.0)
        recalls.append(rec)
        f1s.append(2 * prec * rec / max(prec + rec, 1e-12))
    return {"accuracy": acc,
            "balanced_accuracy": float(np.mean(recalls)),
            "macro_f1": float(np.mean(f1s))}
