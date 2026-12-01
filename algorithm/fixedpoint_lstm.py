"""
fixedpoint_lstm.py — R1 hardware baseline: fixed-point LSTM cell contract.

The specification the LSTM RTL (rtl/src/lstm_cell.v) must reproduce bit-for-bit.
Builds ONLY on the frozen primitives in fixedpoint.py (mac, saturation,
rounding, nonlinearities) — the CfC contract itself is untouched.

Why an LSTM as the silicon baseline (CLAUDE.md section 15, R1)
--------------------------------------------------------------
With xin = concat(x_t, h_prev), a standard LSTM cell has exactly FOUR linear
projections of shape [H, IN+H] — the gates i, f, g, o — the same count and
shape as the CfC's four projections (W1, W2, Wa, Wb). Weight storage and MAC
work per timestep are therefore IDENTICAL at equal hidden size; the two cells
differ only in

  * recurrent state:  LSTM carries TWO words per unit (h and c) vs CfC's one,
  * elementwise math: LSTM needs 3 sigmoids + 2 tanh + 3 products per unit
    (f*c, i*g, o*tanh(c')) vs CfC's 1 sigmoid + 2 tanh + 2 products,
  * a dependent nonlinearity: tanh(c_new) must follow the c update, which
    costs a second elementwise pass in the folded microarchitecture.

That makes the comparison a controlled measurement of what the CfC's
closed-form gating buys in silicon.

Per-timestep cell (PyTorch nn.LSTM semantics, gate order i, f, g, o)
    xin   = concat(x_t, h_prev)                 # W-bit each
    pre_i = mac(Wi, xin, bi)                    # Q(I.F), saturated
    pre_f = mac(Wf, xin, bf)
    pre_g = mac(Wg, xin, bg)
    pre_o = mac(Wo_g, xin, bo_g)
    i = SIGMOID(pre_i);  f = SIGMOID(pre_f);  g = TANH(pre_g);  o = SIGMOID(pre_o)
    c_new = sat( round_shift( f*c_prev + i*g , F ) )     # 2 products at 2F frac
    h_new = sat( round_shift( o * TANH(c_new) , F ) )    # 1 product at 2F frac
Readout:  logit = mac(Wro, h_final, bro)

Baseline design point: the dp2 format (W=8, F=4, LUT nonlinearity, 6-bit
address) — the CfC sweep's accuracy-preserving point.
"""

from __future__ import annotations
import numpy as np

from fixedpoint import (FxpConfig, to_fixed, mac, apply_tanh, apply_sigmoid,
                        make_luts, _sat, _round_shift)

# The one LSTM design point run through the ASIC flow (mirrors dp2_8b_lut).
LSTM_POINT = FxpConfig(name="lstm_8b_lut", W=8, F=4, nonlin="lut", lut_bits=6)

GATE_KEYS = ["Wi", "bi", "Wf", "bf", "Wg", "bg", "Wog", "bog", "Wo", "bo"]


def quantize_weights(Wf_, cfg: FxpConfig):
    q = {k: to_fixed(Wf_[k], cfg) for k in GATE_KEYS}
    q["hidden_size"] = int(Wf_["hidden_size"])
    q["input_size"] = int(Wf_["input_size"])
    return q


def fx_cell_step(Wq, x_int, h_int, c_int, cfg: FxpConfig, luts):
    xin = np.concatenate([x_int, h_int])
    iv = apply_sigmoid(mac(Wq["Wi"], xin, Wq["bi"], cfg), cfg, luts)
    fv = apply_sigmoid(mac(Wq["Wf"], xin, Wq["bf"], cfg), cfg, luts)
    gv = apply_tanh(mac(Wq["Wg"], xin, Wq["bg"], cfg), cfg, luts)
    ov = apply_sigmoid(mac(Wq["Wog"], xin, Wq["bog"], cfg), cfg, luts)
    c_new = _sat(_round_shift(fv.astype(np.int64) * c_int
                              + iv.astype(np.int64) * gv, cfg.F), cfg)
    tc = apply_tanh(c_new, cfg, luts)
    h_new = _sat(_round_shift(ov.astype(np.int64) * tc, cfg.F), cfg)
    return h_new, c_new


def fx_run_sequence(Wq, x_seq_int, cfg: FxpConfig, luts):
    H = Wq["hidden_size"]
    h = np.zeros(H, dtype=np.int64)
    c = np.zeros(H, dtype=np.int64)
    for t in range(x_seq_int.shape[0]):
        h, c = fx_cell_step(Wq, x_seq_int[t], h, c, cfg, luts)
    logit = mac(Wq["Wo"], h, Wq["bo"], cfg)
    return h, c, int(logit[0])
