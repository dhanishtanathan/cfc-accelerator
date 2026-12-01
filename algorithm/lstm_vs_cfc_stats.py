"""
lstm_vs_cfc_stats.py — R1: paired uncertainty for the CfC-vs-LSTM accuracy claim.

The silicon comparison (plot_pareto.py: cfc_vs_lstm_8b) says the two cells
deliver "the same task accuracy" at very different PPA. This script makes that
claim defensible the same way the design-point claims were made defensible:
paired DeLong on the SAME 600 held-out patients, for
    float CfC  vs float LSTM      (architecture difference, no quantization)
    dp2 (8b CfC) vs 8b LSTM       (as-built silicon design points)
    float LSTM vs 8b LSTM         (LSTM's own quantization cost)

Output: results/lstm_vs_cfc_stats.json
"""

import os
import json
import math
import numpy as np

import cfc_common as C
import fixedpoint as fx
import fixedpoint_lstm as fxl
import quantize_sweep as qs
import lstm_baseline as LB
from accuracy_stats import delong_cov, _phi

Z95 = 1.959963985


def main():
    ds = C.load_dataset()
    Xf = ds["x_test"].numpy().astype(np.float64)
    y = ds["y_test"].numpy().astype(np.int64)

    # CfC: float + dp2 (frozen SEED=1234 build)
    Wc = dict(np.load(os.path.join(C.MODELS_DIR, "cfc_baseline_weights.npz")))
    cfc_float = np.array([C.run_sequence(Wc, Xf[i])[1] for i in range(len(Xf))])
    cfg2 = [c for c in fx.DESIGN_POINTS() if c.name == "dp2_8b_lut"][0]
    Wq2 = fx.quantize_weights(Wc, cfg2)
    cfc_dp2 = qs.brun(Wq2, fx.to_fixed(Xf, cfg2), cfg2,
                      fx.make_luts(cfg2)).astype(np.float64)

    # LSTM: float + 8b LUT (same protocol/split)
    Wl = dict(np.load(os.path.join(C.MODELS_DIR, "lstm_baseline_weights.npz")))
    lstm_float = np.array([LB.run_sequence(Wl, Xf[i])[2] for i in range(len(Xf))])
    cfgL = fxl.LSTM_POINT
    WqL = fxl.quantize_weights(Wl, cfgL)
    lutsL = fx.make_luts(cfgL)
    XiL = fx.to_fixed(Xf, cfgL)
    lstm_q = np.array([fxl.fx_run_sequence(WqL, XiL[i], cfgL, lutsL)[2]
                       for i in range(len(XiL))], dtype=np.float64)

    names = ["cfc_float", "cfc_dp2_8b_lut", "lstm_float", "lstm_8b_lut"]
    scores = np.vstack([cfc_float, cfc_dp2, lstm_float, lstm_q])
    auc, cov = delong_cov(scores, y)

    per_point = {nm: {"auroc": float(auc[k]),
                      "delong_ci95": [float(auc[k] - Z95 * math.sqrt(cov[k, k])),
                                      float(auc[k] + Z95 * math.sqrt(cov[k, k]))]}
                 for k, nm in enumerate(names)}

    idx = {nm: i for i, nm in enumerate(names)}
    comparisons = []
    for a, b in [("cfc_float", "lstm_float"),
                 ("cfc_dp2_8b_lut", "lstm_8b_lut"),
                 ("lstm_float", "lstm_8b_lut")]:
        i, j = idx[a], idx[b]
        delta = auc[i] - auc[j]
        se = math.sqrt(max(cov[i, i] + cov[j, j] - 2 * cov[i, j], 0.0))
        p = 2.0 * (1.0 - _phi(abs(delta / se))) if se > 0 else 1.0
        comparisons.append({"a": a, "b": b, "delta_auroc": float(delta),
                            "se": float(se),
                            "ci95": [float(delta - Z95 * se), float(delta + Z95 * se)],
                            "p_value": float(p),
                            "significant_0.05": bool(p < 0.05)})
        print(f"{a} vs {b}:  dAUROC={delta:+.4f}  se={se:.4f}  p={p:.3f}")

    out = {"n_test": int(len(y)), "per_point": per_point,
           "paired_delong": comparisons,
           "note": "paired on the same 600 held-out patients; the as-built "
                   "silicon comparison row is cfc_dp2_8b_lut vs lstm_8b_lut"}
    with open(os.path.join(C.RESULTS_DIR, "lstm_vs_cfc_stats.json"), "w") as f:
        json.dump(out, f, indent=2)
    for nm in names:
        d = per_point[nm]
        print(f"{nm:16s} AUROC={d['auroc']:.4f}  CI95=[{d['delong_ci95'][0]:.3f}, "
              f"{d['delong_ci95'][1]:.3f}]")
    print("wrote results/lstm_vs_cfc_stats.json")


if __name__ == "__main__":
    main()
