"""
saturation_profile.py — R5-7: diagnose WHERE quantization hurts, per design point.

Runs the frozen-seed test set of both benchmarks (PhysioNet mortality, UCI-HAR)
through the batched fixed-point pipeline with the observation-only counters in
fixedpoint.py enabled, and records, per design point:

  * mac         — % of MAC outputs (all 5 projections) that saturate to the word
  * gate_add    — % of ta+tb sums that saturate before the sigmoid
  * tanh_in     — % of tanh pre-activations outside the representable/linear
                  region (LUT: outside the [-8, 8) table span; PWL: in the
                  clamped |x|>=1 region — different semantics, both reported)
  * sigmoid_in  — same for the sigmoid input path
  * blend       — % of h_new blends that saturate (expected ~0: convex combo)
  * ti_out_hist — histogram of the gate output codes, i.e. the *resolution*
                  actually available to the interpolation gate

Why: dp4's HAR collapse (0.44 balanced acc) was attributed to "quantizing the
activation path" with no evidence, and R5-3's `>>>2`-at-F=2 hypothesis (the PWL
hard-sigmoid at Q1.2 discards the entire fractional part of its input) needs a
number. This script produces both, without touching RTL, weights, or any value
the pipeline computes — counters are pure observation (verified below by
asserting logits are bit-identical with counters on vs off).

Outputs:
    results/saturation_profile.json
    results/saturation_profile.png
"""

import os
import json
import numpy as np

import cfc_common as C
import fixedpoint as fx
import quantize_sweep as qs
import har_benchmark as HB
import har_common as HC

SITES = ["mac", "gate_add", "tanh_in", "sigmoid_in", "blend"]


def profile_one(run_fn, Wq, X_int, cfg, luts):
    """Run once with counters off, once on; assert identical logits; return stats."""
    base = run_fn(Wq, X_int, cfg, luts)
    fx.sat_stats_begin()
    inst = run_fn(Wq, X_int, cfg, luts)
    stats = fx.sat_stats_end()
    assert np.array_equal(base, inst), \
        f"{cfg.name}: instrumentation changed the computation!"
    out = {"sites": {}}
    for s in SITES:
        d = stats.get(s, {"total": 0, "clipped": 0})
        pct = 100.0 * d["clipped"] / d["total"] if d["total"] else 0.0
        out["sites"][s] = {**d, "pct_clipped": round(pct, 4)}
    hist = stats.get("ti_out_hist", {})
    one = 1 << cfg.F
    total = sum(hist.values())
    out["ti_out_hist"] = {k: hist[k] for k in sorted(hist, key=int)}
    out["ti_codes_possible"] = one + 1               # codes 0..2**F inclusive
    out["ti_codes_used"] = len(hist)
    out["ti_max_code_reached"] = max((int(k) for k in hist), default=0)
    out["ti_can_reach_one"] = out["ti_max_code_reached"] >= one
    out["ti_frac_extreme"] = round(
        100.0 * (hist.get("0", 0) + sum(v for k, v in hist.items()
                                        if int(k) >= one)) / total, 4) if total else 0.0
    return out


def main():
    results = {"benchmarks": {}}

    # ---- PhysioNet (frozen seed 1234 checkpoint) ----
    Wf = dict(np.load(os.path.join(C.MODELS_DIR, "cfc_baseline_weights.npz")))
    ds = C.load_dataset()
    Xf = ds["x_test"].numpy().astype(np.float64)
    bench = {}
    for cfg in fx.DESIGN_POINTS():
        Wq = fx.quantize_weights(Wf, cfg)
        luts = fx.make_luts(cfg)
        bench[cfg.name] = profile_one(qs.brun, Wq, fx.to_fixed(Xf, cfg), cfg, luts)
    results["benchmarks"]["physionet"] = bench

    # ---- UCI-HAR (frozen seed 1234 checkpoint) ----
    Wh = dict(np.load(os.path.join(C.MODELS_DIR, "har_cfc_weights.npz")))
    dsh = HC.load_dataset()
    Xh = dsh["x_test"].numpy().astype(np.float64)
    bench = {}
    for cfg in fx.DESIGN_POINTS():
        Wq = fx.quantize_weights(Wh, cfg)
        luts = fx.make_luts(cfg)
        bench[cfg.name] = profile_one(HB.brun_multi, Wq, fx.to_fixed(Xh, cfg), cfg, luts)
    results["benchmarks"]["har"] = bench

    # ---- console summary ----
    for bname, bench in results["benchmarks"].items():
        print(f"\n=== {bname}: % clipped/saturated per site ===")
        print(f"{'design point':14s} " + " ".join(f"{s:>10s}" for s in SITES) +
              "   ti codes used/possible (max reached)")
        for dp, r in bench.items():
            row = " ".join(f"{r['sites'][s]['pct_clipped']:10.2f}" for s in SITES)
            print(f"{dp:14s} {row}   {r['ti_codes_used']}/{r['ti_codes_possible']}"
                  f" (max {r['ti_max_code_reached']},"
                  f" reaches 1.0: {r['ti_can_reach_one']})")

    results["note"] = (
        "Counters are observation-only (logits asserted bit-identical with "
        "counters on/off). PWL '*_in' clipped = input in the flat clamp region; "
        "LUT '*_in' clipped = input outside the [-8,8) table span. ti_out_hist "
        "keys are integer gate codes at F fractional bits (one = 2**F).")
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "saturation_profile.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ---- plot: grouped bars of % clipped per site, one panel per benchmark ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dps = [c.name for c in fx.DESIGN_POINTS()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, bname in zip(axes, ["physionet", "har"]):
        bench = results["benchmarks"][bname]
        x = np.arange(len(dps))
        w = 0.16
        for i, s in enumerate(SITES):
            vals = [bench[dp]["sites"][s]["pct_clipped"] for dp in dps]
            ax.bar(x + (i - 2) * w, vals, w, label=s)
        ax.set_xticks(x)
        ax.set_xticklabels(dps, rotation=20, ha="right")
        ax.set_title(bname)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("% of values clipped / saturated")
    axes[0].legend(fontsize=8)
    fig.suptitle("R5-7: saturation/clamp profile per design point (frozen-seed test sets)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS_DIR, "saturation_profile.png"), dpi=130)
    print("\nWrote results/saturation_profile.{json,png}")


if __name__ == "__main__":
    main()
