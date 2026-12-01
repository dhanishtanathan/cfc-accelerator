"""
precision_bound.py — M3: analytic precision-allocation bound, validated against
the measured saturation profile (R5-7).

Derivation
----------
For one MAC row (projection output o):
    pre_o = sum_j w_oj * xin_j + b_o
with xin = [x_t ; h_{t-1}]. The hidden part is tanh-bounded, |h_j| <= 1; the
input features are z-scored with a measurable max |x_j| <= Xmax (data). Hence

    |pre_o|  <=  sum_{j in x} |w_oj| * Xmax  +  sum_{j in h} |w_oj|  +  |b_o|
             =:  B_o                                             (row bound)

Non-saturation of the Q(I).(F) word requires  B_o <= 2^I  (I = W-1-F integer
bits), i.e.

    I  >=  ceil( log2( max_o B_o ) )        (per projection)

The coarse form quoted in CHANGES.md, I >= log2(N*||w||inf + |b|max), is the
row bound relaxed with |w_oj| <= ||w||inf and Xmax <= 1.

Validation: the measured MAC/gate-add saturation rates from
results/saturation_profile.json (R5-7) must agree with the predicted margin
(2^I vs max_o B_o) at every design point on both benchmarks.

The worst-case bound is a SUFFICIENT condition for zero saturation, not a
failure predictor — simultaneous-extreme inputs never occur, so it is loose by
design. The predictive half of M3 is empirical range analysis: run the FLOAT
model once, collect the pre-activation distribution, and predict each design
point's saturation rate as the tail mass P(|pre_float| > 2^I). This needs no
fixed-point run and no hardware; validation compares it against the measured
fixed-point saturation from R5-7.

Fix proposal (block floating point): a per-projection shared exponent s_p >= 0
scales weights w -> w / 2^{s_p} at quantization time and shifts the MAC result
back, restoring range at 4 bits for the price of one 3-bit field per projection
and a barrel stage on the existing requant shifter.

Outputs: results/precision_bound.json (+ console table).
"""

import os
import json
import numpy as np

import cfc_common as C
import har_common as HC
import fixedpoint as fx

PROJ = [("W1", "b1"), ("W2", "b2"), ("Wa", "ba"), ("Wb", "bb")]


def row_bounds(Wf, Xmax, IN):
    """Worst-case |pre| per projection, split x-part (|x|<=Xmax) / h-part (<=1)."""
    out = {}
    for wk, bk in PROJ:
        W = np.abs(np.asarray(Wf[wk], dtype=np.float64))
        b = np.abs(np.asarray(Wf[bk], dtype=np.float64))
        B = W[:, :IN].sum(axis=1) * Xmax + W[:, IN:].sum(axis=1) + b
        out[wk] = {
            "max_row_bound": float(B.max()),
            "mean_row_bound": float(B.mean()),
            "req_int_bits": int(np.ceil(np.log2(max(B.max(), 1e-12)))),
            "w_inf": float(W.max()),
            "b_max": float(b.max()),
        }
    return out


def coarse_bound(Wf, IN, H):
    N = IN + H
    winf = max(float(np.abs(Wf[wk]).max()) for wk, _ in PROJ)
    bmax = max(float(np.abs(Wf[bk]).max()) for _, bk in PROJ)
    val = N * winf + bmax
    return {"N": N, "w_inf": winf, "b_max": bmax, "value": val,
            "req_int_bits": int(np.ceil(np.log2(val)))}


def bfp_exponents(bounds, I_avail):
    """Per-projection shared exponent restoring non-saturation at I_avail bits."""
    exps = {}
    for wk in bounds:
        need = bounds[wk]["req_int_bits"]
        exps[wk] = max(0, need - I_avail)
    return exps


def float_preact_streams(Wf, X):
    """Run the float recurrence over [B,T,IN]; return concatenated pre-activation
    samples for the MAC outputs (all four projections) and the gate add."""
    B, T, IN = X.shape
    H = int(Wf["hidden_size"])
    h = np.zeros((B, H))
    mac_samples = []
    gate_samples = []
    Ws = {k: np.asarray(Wf[k], dtype=np.float64)
          for k in ("W1", "b1", "W2", "b2", "Wa", "ba", "Wb", "bb")}
    for t in range(T):
        xin = np.concatenate([X[:, t, :], h], axis=1)      # [B, IN+H]
        p1 = xin @ Ws["W1"].T + Ws["b1"]
        p2 = xin @ Ws["W2"].T + Ws["b2"]
        ta = xin @ Ws["Wa"].T + Ws["ba"]
        tb = xin @ Ws["Wb"].T + Ws["bb"]
        mac_samples.append(np.concatenate([p1, p2, ta, tb], axis=1))
        gate_samples.append(ta + tb)
        ti = 1.0 / (1.0 + np.exp(-(ta + tb)))              # ts == 1
        h = np.tanh(p1) * (1.0 - ti) + ti * np.tanh(p2)
    return (np.abs(np.concatenate(mac_samples, axis=None)),
            np.abs(np.concatenate(gate_samples, axis=None)))


def main():
    results = {}

    benches = {}
    Wf_p = dict(np.load(os.path.join(C.MODELS_DIR, "cfc_baseline_weights.npz")))
    ds = C.load_dataset()
    benches["physionet"] = (Wf_p, ds["x_test"].numpy(), 12)
    Wf_h = dict(np.load(os.path.join(C.MODELS_DIR, "har_cfc_weights.npz")))
    dsh = HC.load_dataset()
    benches["har"] = (Wf_h, dsh["x_test"].numpy(), 9)

    sat = json.load(open(os.path.join(C.RESULTS_DIR,
                                      "saturation_profile.json")))

    for bname, (Wf, Xtest, IN) in benches.items():
        H = int(Wf["hidden_size"])
        Xmax = float(np.abs(Xtest).max())
        rb = row_bounds(Wf, Xmax, IN)
        rb1 = row_bounds(Wf, 1.0, IN)          # the ||x||<=1 idealization
        cb = coarse_bound(Wf, IN, H)
        worst = max(v["max_row_bound"] for v in rb.values())
        req = int(np.ceil(np.log2(worst)))
        entry = {
            "IN": IN, "H": H, "Xmax_data": round(Xmax, 3),
            "per_projection": rb,
            "per_projection_xmax1": {k: v["req_int_bits"]
                                     for k, v in rb1.items()},
            "coarse_bound": cb,
            "req_int_bits_overall": req,
            "design_points": {},
        }
        mac_abs, gate_abs = float_preact_streams(
            {**Wf, "hidden_size": H}, np.asarray(Xtest, dtype=np.float64))
        for cfg in fx.DESIGN_POINTS():
            I = cfg.I
            qlim = cfg.qmax / (1 << cfg.F)                # representable max
            meas = sat["benchmarks"][bname].get(cfg.name, {})
            mac_pct = meas.get("sites", {}).get("mac", {}).get("pct_clipped")
            gate_pct = meas.get("sites", {}).get("gate_add",
                                                 {}).get("pct_clipped")
            pred_mac = 100.0 * float(np.mean(mac_abs > qlim))
            pred_gate = 100.0 * float(np.mean(gate_abs > qlim))
            margin_bits = I - req
            entry["design_points"][cfg.name] = {
                "int_bits": I,
                "margin_bits_vs_worst_row": margin_bits,
                "guaranteed_safe": margin_bits >= 0,
                "predicted_mac_sat_pct_from_float": round(pred_mac, 3),
                "measured_mac_sat_pct": mac_pct,
                "predicted_gate_sat_pct_from_float": round(pred_gate, 3),
                "measured_gate_sat_pct": gate_pct,
                "bfp_shared_exponents": bfp_exponents(rb, I),
            }
        results[bname] = entry

    print(f"{'bench':10s} {'dp':14s} {'I':>2s} {'guar':>5s} "
          f"{'pred mac%':>10s} {'meas mac%':>10s} "
          f"{'pred gate%':>11s} {'meas gate%':>11s}")
    for bname, e in results.items():
        for dp, d in e["design_points"].items():
            print(f"{bname:10s} {dp:14s} {d['int_bits']:2d} "
                  f"{str(d['guaranteed_safe']):>5s} "
                  f"{d['predicted_mac_sat_pct_from_float']:10.2f} "
                  f"{d['measured_mac_sat_pct']:10.2f} "
                  f"{d['predicted_gate_sat_pct_from_float']:11.2f} "
                  f"{d['measured_gate_sat_pct']:11.2f}")

    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "precision_bound.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nWrote results/precision_bound.json")


if __name__ == "__main__":
    main()
