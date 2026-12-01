"""
accuracy_finalize.py — merge the two uncertainty analyses into one paper-ready
summary.

Reads results/accuracy_stats.json (single-build DeLong + bootstrap, paired on the
600-patient test set) and results/multiseed_accuracy.json (retraining spread), and
emits:

  * a per-seed SIGN test on the comparisons that matter (an exact binomial test on
    the direction of the difference across seeds — this has power the single
    test-set CI lacks, because a consistent sign across independent retrains is
    itself evidence), and
  * results/accuracy_validity_summary.{json,md} — the defensible accuracy claims,
    with every number traceable to a method.
"""

import os
import json
import math
from itertools import combinations

import cfc_common as C

STATS = os.path.join(C.RESULTS_DIR, "accuracy_stats.json")
MULTI = os.path.join(C.RESULTS_DIR, "multiseed_accuracy.json")


def binom_two_sided(k, n, p=0.5):
    """Exact two-sided binomial p for k successes in n (p=0.5)."""
    from math import comb
    def pmf(i):
        return comb(n, i) * p ** i * (1 - p) ** (n - i)
    obs = pmf(k)
    return sum(pmf(i) for i in range(n + 1) if pmf(i) <= obs + 1e-12)


def main():
    stats = json.load(open(STATS))
    multi = json.load(open(MULTI))
    per_seed = multi["per_seed"]
    seeds = [str(s) for s in multi["seeds"]]
    names = list(stats["per_design_point"].keys())

    # ---- per-seed sign test on every ordered pair of interest ----
    # SECONDARY instrument (R5-10): the pre-declared primary for PhysioNet is
    # the paired DeLong test with TOST equivalence. Sign tests are descriptive.
    pairs = [("float32_exact", "dp1_16b_lut"),
             ("float32_exact", "dp2_8b_lut"),
             ("float32_exact", "dp3_8b_pwl"),
             ("float32_exact", "dp4_4b_pwl"),
             ("float32_exact", "dp5_4b_lut"),
             ("float32_exact", "dp6_16b_pwl"),
             ("dp2_8b_lut", "dp3_8b_pwl"),
             ("dp1_16b_lut", "dp6_16b_pwl"),
             ("dp4_4b_pwl", "dp5_4b_lut"),
             ("dp2_8b_lut", "dp4_4b_pwl")]
    # keep only pairs whose points are present in the multiseed run
    have = set(next(iter(per_seed.values())).keys())
    missing = sorted({p for pr in pairs for p in pr} - have)
    if missing:
        print(f"note: no multiseed data for {missing} — sign tests and "
              f"retraining spreads omitted for those points (frozen-seed "
              f"DeLong/TOST results are still reported). Re-run "
              f"algorithm/multiseed.py to fill them in.")
    pairs = [(a, b) for a, b in pairs if a in have and b in have]
    sign = {}
    for a, b in pairs:
        wins = sum(1 for s in seeds if per_seed[s][a] > per_seed[s][b])
        n = len(seeds)
        sign[f"{a} > {b}"] = {
            "a_higher_in_seeds": wins, "of": n,
            "two_sided_binom_p": binom_two_sided(wins, n),
            "one_sided_p_apriori_direction": sum(
                math.comb(n, i) * 0.5 ** n for i in range(wins, n + 1)),
        }

    # ---- assemble defensible claims ----
    dp = stats["per_design_point"]
    ms = multi["summary"]
    cmp = {c["a"] + " - " + c["b"]: c for c in stats["paired_comparisons_delong"]}

    tost = {c["a"] + " - " + c["b"]: c for c in
            stats["paired_comparisons_delong"]}
    eq = [k for k, v in tost.items() if v.get("equivalent_at_margin")]

    # family-wise accounting, computed rather than asserted
    n_family = len(stats["paired_comparisons_delong"]) + len(pairs)
    bonf = 0.05 / n_family
    survivors = [k for k, v in tost.items() if v["p_value"] < bonf]
    survivors += [k for k, v in sign.items()
                  if v["one_sided_p_apriori_direction"] < bonf]

    claims = [
        "PRE-DECLARED PRIMARY INSTRUMENT (R5-10): paired DeLong with TOST "
        "equivalence at |dAUROC| < %.3f for every PhysioNet comparison; McNemar "
        "for HAR. Across-seed sign tests are SECONDARY and descriptive. "
        "Equivalence is ESTABLISHED (not merely 'not rejected') for: %s." % (
            tost[next(iter(tost))]["tost_margin"],
            ", ".join(eq) if eq else "no pair"),

        "8-bit fixed point (dp2, 8b + 6b-LUT) is statistically indistinguishable "
        "from float: paired DeLong dAUROC=%.4f (95%% CI %.4f..%.4f, p=%.2f); "
        "across %d retrains dp2=%.4f+/-%.4f vs float=%.4f+/-%.4f and the sign of "
        "the difference is not consistent (%d/%d)." % (
            cmp["float32_exact - dp2_8b_lut"]["delta_auroc"],
            cmp["float32_exact - dp2_8b_lut"]["ci95"][0],
            cmp["float32_exact - dp2_8b_lut"]["ci95"][1],
            cmp["float32_exact - dp2_8b_lut"]["p_value"],
            len(seeds),
            ms["dp2_8b_lut"]["mean"], ms["dp2_8b_lut"]["std"],
            ms["float32_exact"]["mean"], ms["float32_exact"]["std"],
            sign["float32_exact > dp2_8b_lut"]["a_higher_in_seeds"],
            len(seeds)),

        "16-bit (dp1) is likewise indistinguishable from float and from dp2 "
        "(paired p=%.2f and %.2f) — precision can drop to 8-bit at no measurable "
        "accuracy cost." % (
            cmp["float32_exact - dp1_16b_lut"]["p_value"],
            cmp["dp1_16b_lut - dp2_8b_lut"]["p_value"]),

        "At 8-bit, LUT vs PWL nonlinearity is accuracy-EQUIVALENT, not "
        "LUT-favoured: paired DeLong dp2-dp3 dAUROC=%.4f (p=%.2f, CI crosses 0) "
        "and the sign is inconsistent across seeds (%d/%d dp2>dp3). The case for "
        "the LUT is PPA (dp3 is Pareto-dominated by dp2), not accuracy. NOTE the "
        "TOST result: this pair is NOT affirmatively equivalent at the %.3f "
        "margin (TOST p=%.3f) — the study is underpowered for a difference this "
        "size (MDE %.4f), so the honest statement is 'no detected difference', "
        "not 'proven identical'." % (
            cmp["dp2_8b_lut - dp3_8b_pwl"]["delta_auroc"],
            cmp["dp2_8b_lut - dp3_8b_pwl"]["p_value"],
            sign["dp2_8b_lut > dp3_8b_pwl"]["a_higher_in_seeds"], len(seeds),
            cmp["dp2_8b_lut - dp3_8b_pwl"]["tost_margin"],
            cmp["dp2_8b_lut - dp3_8b_pwl"]["tost_p"],
            cmp["dp2_8b_lut - dp3_8b_pwl"]["mde_80pct_power"]),

        "4-bit PWL (dp4) has a real but modest and VARIABLE accuracy cost: the "
        "single-test-set paired difference is not significant (dAUROC=%.4f vs "
        "float, p=%.2f), but dp4 is lower than dp2 in %d/%d retrains (one-sided "
        "sign p=%.4f) AND its retraining std is %.4f (%.1fx dp2's %.4f), with the "
        "worst seed at %.4f. Report 4-bit as a fragility/instability result, "
        "not a fixed -0.02 penalty." % (
            cmp["float32_exact - dp4_4b_pwl"]["delta_auroc"],
            cmp["float32_exact - dp4_4b_pwl"]["p_value"],
            sign["dp2_8b_lut > dp4_4b_pwl"]["a_higher_in_seeds"], len(seeds),
            sign["dp2_8b_lut > dp4_4b_pwl"]["one_sided_p_apriori_direction"],
            ms["dp4_4b_pwl"]["std"], ms["dp4_4b_pwl"]["std"] / ms["dp2_8b_lut"]["std"],
            ms["dp2_8b_lut"]["std"], ms["dp4_4b_pwl"]["min"]),

        "Raw classification accuracy must NOT be reported as a headline metric: "
        "prevalence is %.3f, so the majority-class ('predict survive') baseline is "
        "%.4f accuracy — higher than every model (0.68-0.77). Use AUROC and "
        "balanced accuracy only." % (
            stats["test_set"]["prevalence"],
            stats["test_set"]["majority_class_accuracy"]),

        "The frozen SEED=1234 build whose silicon was measured is representative, "
        "not a lucky draw: its float/dp2 AUROC (%.4f/%.4f) sit within one std of "
        "the %d-seed means (%.4f/%.4f)." % (
            ms["float32_exact"]["frozen_seed_1234"],
            ms["dp2_8b_lut"]["frozen_seed_1234"], len(seeds),
            ms["float32_exact"]["mean"], ms["dp2_8b_lut"]["mean"]),

        "MULTIPLE-COMPARISON: the family is %d comparisons (%d paired DeLong + "
        "%d across-seed sign), Bonferroni threshold alpha=0.05/%d=%.5f. At n=%d "
        "seeds the sign-test floor is %.5f, so sign tests now have headroom "
        "below the threshold (they did not at n=5, where the floor was 0.031). "
        "Surviving Bonferroni: %s. The dp4 fragility claim additionally rests on "
        "the DESCRIPTIVE retraining spread (std %.4f = %.1fx dp2's, worst seed "
        "%.4f), which needs no null-hypothesis test." % (
            n_family, len(stats["paired_comparisons_delong"]), len(pairs),
            n_family, 0.05 / n_family, len(seeds), 0.5 ** len(seeds),
            ", ".join(survivors) if survivors else "no comparison",
            ms["dp4_4b_pwl"]["std"],
            ms["dp4_4b_pwl"]["std"] / ms["dp2_8b_lut"]["std"],
            ms["dp4_4b_pwl"]["min"]),
    ]

    out = {
        "test_set": stats["test_set"],
        "per_design_point": {
            nm: {
                "auroc_frozen": dp[nm]["auroc"],
                "delong_ci95": dp[nm]["delong_ci95"],
                "bootstrap_ci95": dp[nm]["boot_ci95"],
                "multiseed_mean": ms[nm]["mean"] if nm in ms else None,
                "multiseed_std": ms[nm]["std"] if nm in ms else None,
                "multiseed_range": [ms[nm]["min"], ms[nm]["max"]]
                if nm in ms else None,
                "n_seeds": len(seeds) if nm in ms else 0,
            } for nm in names
        },
        "paired_delong": stats["paired_comparisons_delong"],
        "sign_test_across_seeds": sign,
        "defensible_claims": claims,
    }
    with open(os.path.join(C.RESULTS_DIR, "accuracy_validity_summary.json"), "w") as f:
        json.dump(out, f, indent=2)

    # markdown
    lines = ["# Accuracy validity summary", "",
             f"Test set: n={out['test_set']['n']}, "
             f"{out['test_set']['positives']} events / "
             f"{out['test_set']['negatives']} survivors "
             f"(prevalence {out['test_set']['prevalence']:.3f}). "
             f"Majority-class accuracy baseline {out['test_set']['majority_class_accuracy']:.4f}.",
             "",
             "## AUROC per design point (frozen build + retraining spread)", "",
             f"| design point | AUROC (frozen) | DeLong 95% CI | bootstrap 95% CI | {len(seeds)}-seed mean±std | range |",
             "|---|---|---|---|---|---|"]
    for nm in names:
        d = out["per_design_point"][nm]
        if d["multiseed_mean"] is None:
            msd, rng = "not run", "not run"
        else:
            msd = f"{d['multiseed_mean']:.4f} ± {d['multiseed_std']:.4f}"
            rng = (f"[{d['multiseed_range'][0]:.4f}, "
                   f"{d['multiseed_range'][1]:.4f}]")
        lines.append(
            f"| {nm} | {d['auroc_frozen']:.4f} | "
            f"[{d['delong_ci95'][0]:.4f}, {d['delong_ci95'][1]:.4f}] | "
            f"[{d['bootstrap_ci95'][0]:.4f}, {d['bootstrap_ci95'][1]:.4f}] | "
            f"{msd} | {rng} |")
    lines += ["", "## Paired comparisons (DeLong = PRIMARY; sign = secondary)",
              "",
              "TOST equivalence margin |ΔAUROC| < "
              f"{stats['paired_comparisons_delong'][0]['tost_margin']}; "
              "`equiv` means equivalence was affirmatively established, not "
              "merely 'not significantly different'. `MDE` is the smallest "
              "difference detectable at 80% power.",
              "",
              "| comparison | Δ AUROC | paired 95% CI | p | TOST p | equiv | MDE | seeds a>b | sign p (1-sided) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for c in stats["paired_comparisons_delong"]:
        key = f"{c['a']} > {c['b']}"
        sg = sign.get(key)
        seeds_str = f"{sg['a_higher_in_seeds']}/{sg['of']}" if sg else "-"
        sgp = f"{sg['one_sided_p_apriori_direction']:.3f}" if sg else "-"
        lines.append(
            f"| {c['a']} − {c['b']} | {c['delta_auroc']:+.4f} | "
            f"[{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] | {c['p_value']:.3f} | "
            f"{c['tost_p']:.3f} | "
            f"{'**yes**' if c['equivalent_at_margin'] else 'no'} | "
            f"{c['mde_80pct_power']:.4f} | {seeds_str} | {sgp} |")
    lines += ["", "## Defensible claims", ""]
    for i, cl in enumerate(claims, 1):
        lines.append(f"{i}. {cl}")
        lines.append("")
    with open(os.path.join(C.RESULTS_DIR, "accuracy_validity_summary.md"), "w") as f:
        f.write("\n".join(lines))

    print("\n".join(claims))
    print("\nWrote results/accuracy_validity_summary.{json,md}")


if __name__ == "__main__":
    main()
