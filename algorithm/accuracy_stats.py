"""
accuracy_stats.py — uncertainty quantification for the design-point accuracy table.

The Phase-2 sweep reports a single AUROC per design point on one held-out test
set (n=600, 97 deceased / 503 survivors). Those point estimates are correct but
say nothing about whether the differences between design points are real or
noise. This script attaches that missing uncertainty, using two independent
methods on the SAME 600 patients (so every comparison is paired):

  1. DeLong (fast, Sun & Xu 2014 form): analytic variance/covariance of the
     correlated AUROCs. Gives a 95% CI per design point AND a paired
     difference-CI + two-sided p-value for each pair of interest. Because the
     same patients are scored by every design point, the paired difference
     variance (S_ii + S_jj - 2 S_ij) is far tighter than the marginal
     Hanley-McNeil CI (~+/-0.056 here) — this is what lets us say whether 8-bit
     really matches float.

  2. Stratified bootstrap (2000 resamples, positives and negatives resampled
     separately to hold prevalence fixed): a distribution-free cross-check on
     both the per-point CIs and the paired differences.

No retraining and no RTL change: this only re-scores the frozen SEED=1234 build
(cfc_baseline_weights.npz) — the exact instance whose silicon PPA was measured.

Outputs:
    results/accuracy_stats.json   per-point CIs + paired comparison table
    results/accuracy_stats.png    AUROC per design point with DeLong 95% CI bars
"""

import os
import json
import math
import numpy as np

import cfc_common as C
import fixedpoint as fx
import quantize_sweep as qs   # reuse the verified batched fixed-point scorer

BOOT = 2000
BOOT_SEED = 20260710
TOST_MARGIN = 0.01     # R5-10: pre-specified equivalence margin, |dAUROC| < 0.01


# ---------------------------------------------------------------------------
# Per-patient scores for float + every frozen design point (paired columns)
# ---------------------------------------------------------------------------
def score_all():
    Wf = dict(np.load(os.path.join(C.MODELS_DIR, "cfc_baseline_weights.npz")))
    ds = C.load_dataset()
    Xf = ds["x_test"].numpy().astype(np.float64)          # [B, T, F]
    y = ds["y_test"].numpy().astype(np.int64)

    names = ["float32_exact"]
    scores = [np.array([C.run_sequence(Wf, Xf[i])[1] for i in range(len(Xf))],
                       dtype=np.float64)]
    for cfg in fx.DESIGN_POINTS():
        Wq = fx.quantize_weights(Wf, cfg)
        luts = fx.make_luts(cfg)
        X_int = fx.to_fixed(Xf, cfg)
        scores.append(qs.brun(Wq, X_int, cfg, luts).astype(np.float64))
        names.append(cfg.name)
    return names, np.vstack(scores), y      # scores: [K, B]


# ---------------------------------------------------------------------------
# Fast DeLong for K correlated ROC curves on shared labels
# ---------------------------------------------------------------------------
def delong_cov(scores, y):
    """Return (auc[K], cov[K,K]) via the structural-component form of DeLong."""
    pos = scores[:, y == 1]          # [K, m]
    neg = scores[:, y == 0]          # [K, n]
    K, m = pos.shape
    n = neg.shape[1]

    auc = np.empty(K)
    V10 = np.empty((K, m))           # positive-side structural components
    V01 = np.empty((K, n))           # negative-side structural components
    for k in range(K):
        # psi(x, y) = 1 if x>y, 0.5 if tie, 0 if x<y  -> [m, n]
        d = pos[k][:, None] - neg[k][None, :]
        psi = (d > 0).astype(np.float64) + 0.5 * (d == 0)
        V10[k] = psi.mean(axis=1)
        V01[k] = psi.mean(axis=0)
        auc[k] = V10[k].mean()

    # ddof=1 covariance across the K predictors, then combine the two sides
    S10 = np.cov(V10, ddof=1)        # [K, K]
    S01 = np.cov(V01, ddof=1)
    if K == 1:                       # np.cov returns scalar for 1 row
        S10 = S10.reshape(1, 1)
        S01 = S01.reshape(1, 1)
    cov = S10 / m + S01 / n
    return auc, cov


def _phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def delong_report(names, scores, y):
    auc, cov = delong_cov(scores, y)
    z95 = 1.959963985
    per_point = {}
    for k, nm in enumerate(names):
        se = math.sqrt(cov[k, k])
        per_point[nm] = {
            "auroc": float(auc[k]),
            "delong_se": float(se),
            "delong_ci95": [float(auc[k] - z95 * se), float(auc[k] + z95 * se)],
        }

    # paired comparisons that matter for the paper's claims
    pairs = [
        ("float32_exact", "dp1_16b_lut"),
        ("float32_exact", "dp2_8b_lut"),
        ("float32_exact", "dp3_8b_pwl"),
        ("float32_exact", "dp4_4b_pwl"),
        ("float32_exact", "dp5_4b_lut"),
        ("float32_exact", "dp6_16b_pwl"),
        ("dp2_8b_lut", "dp3_8b_pwl"),   # isolates nonlinearity at fixed 8-bit
        ("dp1_16b_lut", "dp6_16b_pwl"), # isolates nonlinearity at 16-bit
        ("dp4_4b_pwl", "dp5_4b_lut"),   # isolates nonlinearity at 4-bit
        ("dp1_16b_lut", "dp2_8b_lut"),  # 16b vs 8b, LUT held
        ("dp2_8b_lut", "dp4_4b_pwl"),   # frontier trade
    ]
    idx = {nm: i for i, nm in enumerate(names)}
    comparisons = []
    for a, b in pairs:
        i, j = idx[a], idx[b]
        delta = auc[i] - auc[j]
        var = cov[i, i] + cov[j, j] - 2 * cov[i, j]
        se = math.sqrt(max(var, 0.0))
        if se == 0.0:
            zstat, p = 0.0, 1.0
            p_tost = 0.0
        else:
            zstat = delta / se
            p = 2.0 * (1.0 - _phi(abs(zstat)))
            # R5-10 TOST equivalence at the pre-specified margin: the pair is
            # EQUIVALENT (|delta| < TOST_MARGIN) when max of the two one-sided
            # p-values is < 0.05. This is the affirmative test that replaces
            # "p>0.05 => no loss".
            p_lower = 1.0 - _phi((delta + TOST_MARGIN) / se)   # H0: d <= -m
            p_upper = _phi((delta - TOST_MARGIN) / se)         # H0: d >= +m
            p_tost = max(p_lower, p_upper)
        comparisons.append({
            "a": a, "b": b,
            "delta_auroc": float(delta),
            "se": float(se),
            "ci95": [float(delta - z95 * se), float(delta + z95 * se)],
            "z": float(zstat), "p_value": float(p),
            "significant_0.05": bool(p < 0.05),
            "tost_margin": TOST_MARGIN,
            "tost_p": float(p_tost),
            "equivalent_at_margin": bool(p_tost < 0.05),
            # minimum detectable effect at 80% power, alpha=.05 two-sided
            "mde_80pct_power": float((1.959963985 + 0.8416212) * se),
        })
    return per_point, comparisons


# ---------------------------------------------------------------------------
# Stratified bootstrap cross-check
# ---------------------------------------------------------------------------
def _auc_fast(score, y):
    # rank-based AUROC with tie-averaged ranks
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    npos = y.sum(); nneg = len(y) - npos
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def bootstrap_report(names, scores, y, pairs):
    rng = np.random.default_rng(BOOT_SEED)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    K = len(names)
    boot_auc = np.empty((BOOT, K))
    idx_map = {nm: i for i, nm in enumerate(names)}
    boot_delta = {f"{a}|{b}": np.empty(BOOT) for a, b in pairs}
    for bi in range(BOOT):
        p = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        q = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        sel = np.concatenate([p, q])
        ys = y[sel]
        for k in range(K):
            boot_auc[bi, k] = _auc_fast(scores[k, sel], ys)
        for a, b in pairs:
            boot_delta[f"{a}|{b}"][bi] = (boot_auc[bi, idx_map[a]] -
                                          boot_auc[bi, idx_map[b]])
    out_points = {}
    for k, nm in enumerate(names):
        lo, hi = np.percentile(boot_auc[:, k], [2.5, 97.5])
        out_points[nm] = {"boot_ci95": [float(lo), float(hi)],
                          "boot_mean": float(boot_auc[:, k].mean())}
    out_pairs = {}
    for a, b in pairs:
        arr = boot_delta[f"{a}|{b}"]
        lo, hi = np.percentile(arr, [2.5, 97.5])
        # two-sided bootstrap p: fraction of resamples on the far side of 0
        frac = float((arr <= 0).mean())
        p = 2.0 * min(frac, 1.0 - frac)
        out_pairs[f"{a} - {b}"] = {"delta_ci95": [float(lo), float(hi)],
                                   "boot_p": p}
    return out_points, out_pairs


# ---------------------------------------------------------------------------
def hanley_mcneil_marginal(auc, npos, nneg):
    """The (wrong-for-paired-comparison) marginal CI, reported for contrast."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc * auc / (1 + auc)
    se = math.sqrt((auc * (1 - auc) + (npos - 1) * (q1 - auc * auc) +
                    (nneg - 1) * (q2 - auc * auc)) / (npos * nneg))
    return se


def main():
    names, scores, y = score_all()
    npos = int(y.sum()); nneg = int(len(y) - npos)
    print(f"test set: n={len(y)}  positives={npos}  negatives={nneg}  "
          f"prevalence={npos/len(y):.4f}")
    maj_acc = max(npos, nneg) / len(y)
    print(f"majority-class accuracy baseline = {maj_acc:.4f} "
          f"(any model below this is worse than 'predict survive')")

    per_point, comparisons = delong_report(names, scores, y)
    pairs = [(c["a"], c["b"]) for c in comparisons]
    boot_points, boot_pairs = bootstrap_report(names, scores, y, pairs)

    # marginal HM CI on the float point, for the paper's "why paired matters" line
    hm_se = hanley_mcneil_marginal(per_point["float32_exact"]["auroc"], npos, nneg)

    print("\nPer design point  (AUROC  DeLong-95%CI  bootstrap-95%CI):")
    for nm in names:
        d = per_point[nm]; b = boot_points[nm]
        print(f"  {nm:16s}  {d['auroc']:.4f}  "
              f"[{d['delong_ci95'][0]:.4f}, {d['delong_ci95'][1]:.4f}]  "
              f"boot[{b['boot_ci95'][0]:.4f}, {b['boot_ci95'][1]:.4f}]")

    print("\nPaired comparisons (delta AUROC, paired 95% CI, p):")
    for c in comparisons:
        star = " *" if c["significant_0.05"] else ""
        eq = " EQUIV" if c["equivalent_at_margin"] else ""
        print(f"  {c['a']:14s} - {c['b']:12s}  d={c['delta_auroc']:+.4f}  "
              f"CI[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]  p={c['p_value']:.3f}"
              f"  tost_p={c['tost_p']:.3f}  mde={c['mde_80pct_power']:.4f}"
              f"{star}{eq}")

    out = {
        "test_set": {"n": len(y), "positives": npos, "negatives": nneg,
                     "prevalence": npos / len(y),
                     "majority_class_accuracy": maj_acc},
        "method": {
            "primary_instrument": (
                "PRE-DECLARED (R5-10): the primary instrument for every "
                "PhysioNet design-point comparison is the paired DeLong test "
                "on the frozen-seed test scores, with TOST equivalence at "
                "|dAUROC| < 0.01; for HAR it is McNemar on paired test "
                "predictions. Across-seed sign tests are SECONDARY and "
                "descriptive everywhere. No claim may switch instruments."),
            "tost": f"two one-sided tests, margin {TOST_MARGIN}, "
                    "equivalence when max(p_lower, p_upper) < 0.05",
            "delong": "Sun & Xu (2014) fast DeLong, structural components, "
                      "normal 95% CI (z=1.96)",
            "bootstrap": f"stratified (pos/neg separate) {BOOT} resamples, "
                         f"percentile CI, seed={BOOT_SEED}",
            "marginal_hanley_mcneil_se_float": hm_se,
            "marginal_hanley_mcneil_ci95_float":
                [per_point["float32_exact"]["auroc"] - 1.96 * hm_se,
                 per_point["float32_exact"]["auroc"] + 1.96 * hm_se],
            "note": "marginal HM CI is the WRONG yardstick for design-point "
                    "differences (they are paired on the same 600 patients); "
                    "use the paired DeLong/bootstrap difference CIs.",
        },
        "per_design_point": {nm: {**per_point[nm], **boot_points[nm]}
                             for nm in names},
        "paired_comparisons_delong": comparisons,
        "paired_comparisons_bootstrap": boot_pairs,
    }
    os.makedirs(C.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(C.RESULTS_DIR, "accuracy_stats.json"), "w") as f:
        json.dump(out, f, indent=2)

    # ---- publication figure: AUROC with DeLong CI bars ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = np.arange(len(names))
    au = [per_point[nm]["auroc"] for nm in names]
    lo = [per_point[nm]["auroc"] - per_point[nm]["delong_ci95"][0] for nm in names]
    hi = [per_point[nm]["delong_ci95"][1] - per_point[nm]["auroc"] for nm in names]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.errorbar(xs, au, yerr=[lo, hi], fmt="o", capsize=5, lw=2, ms=7,
                color="#1f77b4", label="AUROC +/- DeLong 95% CI")
    ax.axhline(au[0], color="gray", ls=":", lw=1, label="float AUROC")
    ax.axhspan = ax.fill_between(
        xs, au[0] - 1.96 * hm_se, au[0] + 1.96 * hm_se,
        color="orange", alpha=0.12,
        label="marginal HM 95% CI (float)  <- too wide for paired claims")
    ax.set_xticks(xs); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("test AUROC"); ax.set_ylim(0.70, 0.82)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Design-point AUROC with confidence intervals "
                 f"(n={len(y)}, {npos} events)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.RESULTS_DIR, "accuracy_stats.png"), dpi=130)
    print(f"\nWrote results/accuracy_stats.json + accuracy_stats.png")


if __name__ == "__main__":
    main()
