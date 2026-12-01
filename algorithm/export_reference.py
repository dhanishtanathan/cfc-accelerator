"""
export_reference.py — Phase 2: bit-exact reference vectors for RTL verification.

For each frozen design point, writes a self-contained directory under
rtl/tb/vectors/<dp>/ containing everything the Verilog needs to be checked
bit-for-bit:

    meta.json            dims + format (W, F, nonlin, lut_bits)
    W1.hex ... bo.hex     quantized weights/biases, two's-complement hex, one/line
    tanh_lut.hex          nonlinearity tables (LUT design points only)
    sigmoid_lut.hex
    seq_x.hex             N_SEQ test sequences, row-major [seq][t][feat]
    seq_h.hex             expected hidden state after every step [seq][t][hidden]
    seq_logit.hex         expected readout logit per sequence [seq]
    cell_vectors.hex      standalone single-step vectors: xin, h_prev -> h_new

All expected values come from fixedpoint.py (the arithmetic contract), so an RTL
match here is a match against the exact software design point.
"""

import os
import json
import numpy as np

import cfc_common as C
import fixedpoint as fx

np.random.seed(C.SEED)

N_SEQ = 16          # full sequences exported per design point
N_CELL = 64         # standalone single-step vectors per design point
VEC_ROOT = os.path.join(C.HERE, "..", "rtl", "tb", "vectors")


def twos_hex(v, W):
    """Signed int -> W-bit two's-complement, zero-padded hex string."""
    nib = (W + 3) // 4
    v = int(v) & ((1 << W) - 1)
    return format(v, "0{}x".format(nib))


def write_hex(path, arr, W):
    arr = np.asarray(arr).reshape(-1)
    with open(path, "w") as f:
        f.write("\n".join(twos_hex(v, W) for v in arr) + "\n")


def export_dp(cfg, Wf, X_test):
    d = os.path.join(VEC_ROOT, cfg.name)
    os.makedirs(d, exist_ok=True)
    Wq = fx.quantize_weights(Wf, cfg)
    luts = fx.make_luts(cfg)
    H, Fdim = Wq["hidden_size"], Wq["input_size"]

    # weights / biases
    for k in ["W1", "b1", "W2", "b2", "Wa", "ba", "Wb", "bb", "Wo", "bo"]:
        write_hex(os.path.join(d, k + ".hex"), Wq[k], cfg.W)
    if luts is not None:
        write_hex(os.path.join(d, "tanh_lut.hex"), luts["tanh"], cfg.W)
        write_hex(os.path.join(d, "sigmoid_lut.hex"), luts["sigmoid"], cfg.W)

    # full-sequence stimulus + expected at Δt=1 (bit-exact via fx_run_sequence).
    # These are also the GLS power workload, so they stay at the benchmark's
    # uniform sampling for comparability with the frozen build.
    Xi = fx.to_fixed(X_test[:N_SEQ], cfg)          # [N_SEQ, T, F]
    seq_h, seq_logit = [], []
    for i in range(N_SEQ):
        h = np.zeros(H, dtype=np.int64)
        for t in range(Xi.shape[1]):
            h = fx.fx_cell_step(Wq, Xi[i, t], h, cfg, luts)
            seq_h.append(h.copy())
        logit = fx.mac(Wq["Wo"], h, Wq["bo"], cfg)
        seq_logit.append(int(logit[0]))
    write_hex(os.path.join(d, "seq_x.hex"), Xi, cfg.W)
    write_hex(os.path.join(d, "seq_h.hex"), np.array(seq_h), cfg.W)
    write_hex(os.path.join(d, "seq_logit.hex"), np.array(seq_logit), cfg.W)

    # M1/R5-1: the same sequences with a NON-CONSTANT log-domain Δt stream —
    # exercises the ts_code port end to end (RTL must match bit-for-bit).
    rng = np.random.default_rng(C.SEED + 77)
    ts_codes = rng.choice([0b00001, 0b00011, 0b00101, 0b00111, 0b01001,
                           0b01101, 0b10001, 0b00010],
                          size=(N_SEQ, Xi.shape[1]))
    ts_h, ts_logit = [], []
    for i in range(N_SEQ):
        h = np.zeros(H, dtype=np.int64)
        for t in range(Xi.shape[1]):
            h = fx.fx_cell_step(Wq, Xi[i, t], h, cfg, luts,
                                ts_code=int(ts_codes[i, t]))
            ts_h.append(h.copy())
        logit = fx.mac(Wq["Wo"], h, Wq["bo"], cfg)
        ts_logit.append(int(logit[0]))
    write_hex(os.path.join(d, "seqts_ts.hex"), ts_codes, 8)
    write_hex(os.path.join(d, "seqts_h.hex"), np.array(ts_h), cfg.W)
    write_hex(os.path.join(d, "seqts_logit.hex"), np.array(ts_logit), cfg.W)

    # standalone single-step cell vectors: realistic h_prev + real inputs,
    # per-vector Δt codes
    rng = np.random.default_rng(C.SEED + hash(cfg.name) % 1000)
    cell_lines = []
    cell_ts = rng.integers(0, 32, N_CELL)
    flat = X_test.reshape(-1, Fdim)
    for n in range(N_CELL):
        x_int = fx.to_fixed(flat[rng.integers(len(flat))], cfg)
        h_prev = fx.to_fixed(rng.uniform(-0.9, 0.9, H), cfg)
        h_new = fx.fx_cell_step(Wq, x_int, h_prev, cfg, luts,
                                ts_code=int(cell_ts[n]))
        row = list(x_int) + list(h_prev) + list(h_new)
        cell_lines.append(" ".join(twos_hex(v, cfg.W) for v in row))
    with open(os.path.join(d, "cell_vectors.hex"), "w") as f:
        f.write("\n".join(cell_lines) + "\n")
    write_hex(os.path.join(d, "cell_ts.hex"), cell_ts, 8)

    meta = {
        "name": cfg.name, "W": cfg.W, "F": cfg.F, "I": cfg.I,
        "nonlin": cfg.nonlin, "lut_bits": cfg.lut_bits if cfg.nonlin == "lut" else None,
        "input_size": int(Fdim), "hidden_size": int(H), "n_steps": int(Xi.shape[1]),
        "n_seq": N_SEQ, "n_cell": N_CELL, "nl_inmax": fx.NL_INMAX,
        "layout": ("weight [out,in] row-major; xin = concat(x_t, h_prev); "
                   "seq_* at ts=1 (code 0b00001); seqts_* / cell_ts carry "
                   "log-domain 5-bit dt codes {k[2:0],m1,m0}"),
    }
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def main():
    Wf = dict(np.load(os.path.join(C.MODELS_DIR, "cfc_baseline_weights.npz")))
    ds = C.load_dataset()
    X_test = ds["x_test"].numpy().astype(np.float64)
    os.makedirs(VEC_ROOT, exist_ok=True)
    index = []
    for cfg in fx.DESIGN_POINTS():
        meta = export_dp(cfg, Wf, X_test)
        index.append(meta)
        print(f"{cfg.name:22s}  W={cfg.W} F={cfg.F} nonlin={cfg.nonlin:3s}  "
              f"-> {os.path.relpath(os.path.join(VEC_ROOT, cfg.name))}/")
    with open(os.path.join(VEC_ROOT, "index.json"), "w") as f:
        json.dump(index, f, indent=2)
    # keep a copy of the frozen design-point summary in results/
    with open(os.path.join(C.RESULTS_DIR, "phase2_frozen_design_points.json"), "w") as f:
        json.dump(index, f, indent=2)
    print(f"\nReference vectors -> {os.path.relpath(VEC_ROOT)}/")


if __name__ == "__main__":
    main()
