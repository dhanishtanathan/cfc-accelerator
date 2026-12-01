"""
har_stats.py — R2 follow-up: paired significance tests for the UCI-HAR sweep,
mirroring the PhysioNet methodology (accuracy_stats.py / accuracy_finalize.py).

Two levels, matching Section 14's reporting rules:
  1. FROZEN RUN (seed 1234): exact McNemar tests on the same 2947 test
     windows — the paired analogue of the DeLong tests used for PhysioNet
     AUROC. b/c = discordant counts; two-sided exact binomial p.
  2. ACROSS SEEDS (n=5): sign tests on balanced accuracy per seed, from
     results/har_benchmark.json (same test as accuracy_finalize.py).

Output: results/har_stats.json and a console table for the paper.

Run inside cfc-env:  python algorithm/har_stats.py
"""

import json
import os
from fractions import Fraction
from math import comb

import numpy as np

import cfc_common as C
import fixedpoint as fx
import har_common as HC
from har_benchmark import float_run, brun_multi

PAIRS = [
    ("float32_exact", "dp1_16b_lut"),
    ("float32_exact", "dp2_8b_lut"),
    ("float32_exact", "dp3_8b_pwl"),
    ("float32_exact", "dp4_4b_pwl"),
    ("float32_exact", "dp5_4b_lut"),
    ("float32_exact", "dp6_16b_pwl"),
    ("dp2_8b_lut", "dp3_8b_pwl"),     # nonlinearity at fixed 8-bit
    ("dp1_16b_lut", "dp6_16b_pwl"),   # nonlinearity at fixed 16-bit
    ("dp4_4b_pwl", "dp5_4b_lut"),     # nonlinearity at fixed 4-bit
    ("dp2_8b_lut", "dp4_4b_pwl"),     # precision floor
]

# R5-10: McNemar is the PRE-DECLARED PRIMARY instrument for HAR (paired
# DeLong with TOST is primary for PhysioNet). Across-seed sign tests are
# secondary and descriptive on both benchmarks, applied uniformly — no claim
# may switch instruments to reach its preferred conclusion.


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test from per-sample correctness vectors."""
    b = int(np.sum(correct_a & ~correct_b))   # A right, B wrong
    c = int(np.sum(~correct_a & correct_b))   # A wrong, B right
    n = b + c
    if n == 0:
        return b, c, 1.0
    k = min(b, c)
    # two-sided exact binomial: 2 * P[X <= k], capped at 1
    # (big-int arithmetic via Fraction — 2**n overflows float for n > 1024)
    p = float(2 * Fraction(sum(comb(n, i) for i in range(k + 1)), 2 ** n))
    return b, c, min(p, 1.0)


def sign_test_counts(diffs):
    """One-sided sign test: P[all-or-more extreme wins | p=0.5]."""
    wins = int(np.sum(np.array(diffs) > 0))
    n = len(diffs)
    # P[X >= wins]
    p = sum(comb(n, i) for i in range(wins, n + 1)) / (2.0 ** n)
    return wins, n, p


def main():
    ds = HC.load_dataset()
    Xf = ds["x_test"].numpy().astype(np.float64)
    y = ds["y_test"].numpy().astype(np.int64)
    Wf = dict(np.load(os.path.join(C.MODELS_DIR, "har_cfc_weights.npz")))

    # per-sample correctness for float + each design point (frozen seed 1234)
    correct = {}
    pred = np.argmax(float_run(Wf, Xf), axis=1)
    correct["float32_exact"] = pred == y
    for cfg in fx.DESIGN_POINTS():
        Wq = fx.quantize_weights(Wf, cfg)
        luts = fx.make_luts(cfg)
        logits = brun_multi(Wq, fx.to_fixed(Xf, cfg), cfg, luts)
        correct[cfg.name] = np.argmax(logits, axis=1) == y

    frozen = {}
    print(f"McNemar (frozen seed 1234, n={len(y)} test windows):")
    for a, b_ in PAIRS:
        nb, nc, p = mcnemar_exact(correct[a], correct[b_])
        acc_a, acc_b = float(correct[a].mean()), float(correct[b_].mean())
        frozen[f"{a}_vs_{b_}"] = {
            "acc_a": acc_a, "acc_b": acc_b,
            "a_right_b_wrong": nb, "a_wrong_b_right": nc, "p_two_sided": p,
        }
        print(f"  {a:14s} ({acc_a:.4f}) vs {b_:12s} ({acc_b:.4f})  "
              f"b={nb:4d} c={nc:4d}  p={p:.2e}")

    # across-seed sign tests on balanced accuracy
    with open(os.path.join(C.RESULTS_DIR, "har_benchmark.json")) as f:
        hb = json.load(f)
    seeds = [str(s) for s in hb["seeds"]]
    have = set(hb["per_seed"][seeds[0]].keys())
    bal = {nm: [hb["per_seed"][s][nm]["balanced_accuracy"] for s in seeds]
           for nm in (["float32_exact"] +
                      [c.name for c in fx.DESIGN_POINTS()]) if nm in have}
    skipped = sorted({p for pr in PAIRS for p in pr} - have)
    if skipped:
        print(f"\nnote: no multiseed HAR data for {skipped} — sign tests "
              "omitted for those (McNemar above is unaffected). Re-run "
              "algorithm/har_benchmark.py to fill them in.")

    across = {}
    print(f"\nSign tests across {len(seeds)} seeds (balanced accuracy):")
    for a, b_ in PAIRS:
        if a not in bal or b_ not in bal:
            continue
        diffs = [xa - xb for xa, xb in zip(bal[a], bal[b_])]
        wins, n, p = sign_test_counts(diffs)
        across[f"{a}_vs_{b_}"] = {
            "a_higher_in": f"{wins}/{n}", "p_one_sided": p,
            "mean_diff": float(np.mean(diffs)),
        }
        print(f"  {a:14s} > {b_:12s} in {wins}/{n} seeds  "
              f"(mean diff {np.mean(diffs):+.4f}, one-sided p={p:.4f})")

    out = {
        "dataset": "UCI-HAR (subject-wise test, n=2947 windows)",
        "frozen_seed_mcnemar": frozen,
        "across_seed_sign_tests": across,
        "primary_instrument": (
            "McNemar on the frozen-seed paired predictions is the PRE-DECLARED "
            "primary instrument for HAR (R5-10); across-seed sign tests are "
            "secondary and descriptive. Applied uniformly to every pair."),
        "caveat": f"{len(PAIRS)} pairs tested at each level with no family-wise "
                  "correction; interpret borderline p-values descriptively "
                  "(same rule as the PhysioNet analysis).",
        "nonlinearity_ordering_note": (
            "The LUT-vs-PWL ordering is PRECISION-DEPENDENT and does not "
            "generalize: at 16-bit LUT wins (dp1 0.8524 vs dp6 0.8375, "
            "p=6.4e-3), at 8-bit PWL wins (dp3 0.8527 vs dp2 0.8239, "
            "p=1.9e-5), at 4-bit PWL wins again (dp4 0.3061 vs dp5 0.2589, "
            "p=3.1e-13). Any claim that 'the nonlinearity is a free "
            "architectural variable' must be scoped to a precision."),
        "precision_floor_note": (
            "R5-3/S4 resolved: 4-bit fails on HAR under BOTH nonlinearities "
            "(dp4 0.3061, dp5 0.2589 vs float 0.8554), so the precision-floor "
            "claim is no longer confounded with the PWL hard-sigmoid. The LUT "
            "is in fact WORSE at 4 bits, matching the R5-7 pre-registered "
            "prediction that gate resolution was not the binding constraint "
            "— MAC range was."),
    }
    with open(os.path.join(C.RESULTS_DIR, "har_stats.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("\nWrote results/har_stats.json")


if __name__ == "__main__":
    main()
