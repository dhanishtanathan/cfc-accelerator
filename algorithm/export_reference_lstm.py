"""
export_reference_lstm.py — R1: bit-exact reference vectors for the LSTM baseline.

Mirror of export_reference.py for the LSTM cell at the dp2 format (W=8, F=4,
6-bit LUT). Writes rtl/tb/vectors/lstm_8b_lut/:

    meta.json                dims + format
    Wi/bi Wf/bf Wg/bg Wog/bog   gate weights/biases (two's-complement hex)
    Wo.hex bo.hex            readout (same names as the CfC dirs)
    tanh_lut.hex sigmoid_lut.hex
    seq_x.hex                N_SEQ test sequences        [seq][t][feat]
    seq_h.hex / seq_c.hex    expected h and c after EVERY step
    seq_logit.hex            expected readout logit per sequence
    cell_vectors.hex         single-step: xin, h_prev, c_prev -> h_new, c_new

Also evaluates the quantized LSTM on the full held-out test set and writes
results/lstm_quantized.json (the accuracy row for the CfC-vs-LSTM table).
"""

import os
import json
import numpy as np

import cfc_common as C
import fixedpoint as fx
import fixedpoint_lstm as fxl
from train import auroc

np.random.seed(C.SEED)

N_SEQ = 16
N_CELL = 64
VEC_ROOT = os.path.join(C.HERE, "..", "rtl", "tb", "vectors")

from export_reference import twos_hex, write_hex


def main():
    cfg = fxl.LSTM_POINT
    Wf_ = dict(np.load(os.path.join(C.MODELS_DIR, "lstm_baseline_weights.npz")))
    ds = C.load_dataset()
    X_test = ds["x_test"].numpy().astype(np.float64)
    y = ds["y_test"].numpy().astype(np.int64)

    d = os.path.join(VEC_ROOT, cfg.name)
    os.makedirs(d, exist_ok=True)
    Wq = fxl.quantize_weights(Wf_, cfg)
    luts = fx.make_luts(cfg)
    H, Fdim = Wq["hidden_size"], Wq["input_size"]

    for k in fxl.GATE_KEYS:
        write_hex(os.path.join(d, k + ".hex"), Wq[k], cfg.W)
    write_hex(os.path.join(d, "tanh_lut.hex"), luts["tanh"], cfg.W)
    write_hex(os.path.join(d, "sigmoid_lut.hex"), luts["sigmoid"], cfg.W)

    # full-sequence stimulus + expected h/c per step (bit-exact)
    Xi = fx.to_fixed(X_test[:N_SEQ], cfg)
    seq_h, seq_c, seq_logit = [], [], []
    for i in range(N_SEQ):
        h = np.zeros(H, dtype=np.int64)
        c = np.zeros(H, dtype=np.int64)
        for t in range(Xi.shape[1]):
            h, c = fxl.fx_cell_step(Wq, Xi[i, t], h, c, cfg, luts)
            seq_h.append(h.copy())
            seq_c.append(c.copy())
        logit = fx.mac(Wq["Wo"], h, Wq["bo"], cfg)
        seq_logit.append(int(logit[0]))
    write_hex(os.path.join(d, "seq_x.hex"), Xi, cfg.W)
    write_hex(os.path.join(d, "seq_h.hex"), np.array(seq_h), cfg.W)
    write_hex(os.path.join(d, "seq_c.hex"), np.array(seq_c), cfg.W)
    write_hex(os.path.join(d, "seq_logit.hex"), np.array(seq_logit), cfg.W)

    # standalone single-step vectors: x, h_prev, c_prev -> h_new, c_new
    rng = np.random.default_rng(C.SEED + hash(cfg.name) % 1000)
    flat = X_test.reshape(-1, Fdim)
    cell_lines = []
    for _ in range(N_CELL):
        x_int = fx.to_fixed(flat[rng.integers(len(flat))], cfg)
        h_prev = fx.to_fixed(rng.uniform(-0.9, 0.9, H), cfg)
        c_prev = fx.to_fixed(rng.uniform(-0.9, 0.9, H), cfg)
        h_new, c_new = fxl.fx_cell_step(Wq, x_int, h_prev, c_prev, cfg, luts)
        row = list(x_int) + list(h_prev) + list(c_prev) + list(h_new) + list(c_new)
        cell_lines.append(" ".join(twos_hex(v, cfg.W) for v in row))
    with open(os.path.join(d, "cell_vectors.hex"), "w") as f:
        f.write("\n".join(cell_lines) + "\n")

    meta = {
        "name": cfg.name, "W": cfg.W, "F": cfg.F, "I": cfg.I,
        "nonlin": cfg.nonlin, "lut_bits": cfg.lut_bits,
        "input_size": int(Fdim), "hidden_size": int(H), "n_steps": int(Xi.shape[1]),
        "n_seq": N_SEQ, "n_cell": N_CELL, "nl_inmax": fx.NL_INMAX,
        "cell": "lstm",
        "layout": "gates i,f,g,o over xin = concat(x_t, h_prev); state = (h, c)",
    }
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Reference vectors -> {os.path.relpath(d)}/")

    # ---- quantized accuracy on the full held-out test set ----
    Xi_all = fx.to_fixed(X_test, cfg)
    logits = np.array([fxl.fx_run_sequence(Wq, Xi_all[i], cfg, luts)[2]
                       for i in range(len(Xi_all))], dtype=np.float64)
    pred = (logits >= 0).astype(np.int64)
    tpr = float((pred[y == 1] == 1).mean())
    tnr = float((pred[y == 0] == 0).mean())
    res = {
        "design_point": cfg.name, "W": cfg.W, "F": cfg.F, "nonlin": cfg.nonlin,
        "auroc": auroc(y, logits), "balanced_accuracy": 0.5 * (tpr + tnr),
        "n_test": int(len(y)),
    }
    with open(os.path.join(C.RESULTS_DIR, "lstm_quantized.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(f"quantized LSTM ({cfg.name}): AUROC={res['auroc']:.4f}  "
          f"bal_acc={res['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
