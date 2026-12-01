"""
plot_pareto.py — Phase 6: accuracy-vs-PPA Pareto frontier (the core result).

Reads hardware/reports/ppa.json, plots AUROC vs cell area / total power /
energy-per-timestep, marks the Pareto-optimal set, and writes:
    hardware/reports/pareto_{area,power,energy}.png
    hardware/reports/pareto_summary.json  (frontier membership + best point)
"""

import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "hardware", "reports")


def pareto_front(rows, cost_key, gain_key="auroc"):
    """Points not dominated: no other point with <= cost and >= gain (one strict)."""
    front = []
    for r in rows:
        dominated = any(
            (o[cost_key] <= r[cost_key] and o[gain_key] >= r[gain_key]) and
            (o[cost_key] < r[cost_key] or o[gain_key] > r[gain_key])
            for o in rows if o is not r
        )
        if not dominated:
            front.append(r["design_point"])
    return front


def plot(rows, cost_key, xlabel, fname, scale=1.0, err_keys=None):
    """CfC design points + Pareto frontier; the R1 LSTM baseline is drawn as a
    separate reference marker (it is a different cell, not a CfC design knob,
    so it does not participate in the frontier)."""
    cfc = [r for r in rows if r.get("cell", "cfc") == "cfc"
           and r.get(cost_key) is not None]
    lstm = [r for r in rows if r.get("cell") == "lstm"
            and r.get(cost_key) is not None]
    front = pareto_front(cfc, cost_key)
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for r in cfc:
        on = r["design_point"] in front
        ax.scatter(r[cost_key] * scale, r["auroc"],
                   s=90 if on else 55, zorder=3,
                   color="#d62728" if on else "#7f7f7f",
                   edgecolor="black", linewidth=0.6)
        ax.annotate(f'{r["design_point"]}\n({r["W"]}b {r["nonlin"]})',
                    (r[cost_key] * scale, r["auroc"]),
                    textcoords="offset points", xytext=(8, -4), fontsize=8)
    # workload spread whiskers (R3): min..max across measured sequences
    if err_keys:
        for r in cfc + lstm:
            if r.get(err_keys[0]) is not None:
                ax.plot([r[err_keys[0]] * scale, r[err_keys[1]] * scale],
                        [r["auroc"], r["auroc"]], "-", color="#444444",
                        lw=1.0, zorder=2, solid_capstyle="butt")
    for r in lstm:
        ax.scatter(r[cost_key] * scale, r["auroc"], s=110, zorder=3,
                   marker="s", color="#1f77b4", edgecolor="black",
                   linewidth=0.6, label="LSTM baseline (same uarch, 8b LUT)")
        ax.annotate(f'{r["design_point"]}',
                    (r[cost_key] * scale, r["auroc"]),
                    textcoords="offset points", xytext=(8, 6), fontsize=8,
                    color="#1f77b4")
    fr = sorted([r for r in cfc if r["design_point"] in front],
                key=lambda r: r[cost_key])
    ax.plot([r[cost_key] * scale for r in fr], [r["auroc"] for r in fr],
            "--", color="#d62728", lw=1.2, zorder=2, label="CfC Pareto frontier")
    ax.set_xlabel(xlabel); ax.set_ylabel("test AUROC")
    ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Accuracy vs {xlabel.split(' [')[0]} (SKY130, post-layout)")
    fig.tight_layout()
    out = os.path.join(REPORTS, fname)
    fig.savefig(out, dpi=140)
    print("wrote", os.path.relpath(out, ROOT))
    return front


def main():
    with open(os.path.join(REPORTS, "ppa.json")) as f:
        rows = json.load(f)

    fronts = {
        "area": plot(rows, "cell_area_um2", "cell area [mm$^2$]",
                     "pareto_area.png", scale=1e-6),
        "power": plot(rows, "power_total_w",
                      "total power [mW] (activity-driven, tt/25C/1.80V)",
                      "pareto_power.png", scale=1e3,
                      err_keys=("power_min_w", "power_max_w")),
        "energy": plot(rows, "energy_nj_per_step",
                       "energy per timestep [nJ] (activity-driven, tt/25C/1.80V)",
                       "pareto_energy.png"),
    }
    rows = [r for r in rows if r.get("cell", "cfc") == "cfc"]  # frontier: CfC only

    # There is NO single "best" point: the frontier is a budget decision, not a
    # scalar optimum. Reporting one winner (e.g. by AUROC/energy) mechanically
    # crowns the cheapest point regardless of its accuracy risk. Instead we name
    # the frontier's two roles and let the accuracy CIs (algorithm/results/
    # accuracy_validity_summary) qualify the aggressive end.
    on_all = [r for r in rows
              if all(r["design_point"] in f for f in fronts.values())]
    frontier = on_all or rows
    by_name = {r["design_point"]: r for r in rows}
    accuracy_preserving = max(frontier, key=lambda r: r["auroc"])
    energy_minimal = min(frontier, key=lambda r: r["energy_nj_per_step"]
                         or float("inf"))
    dominated = [r["design_point"] for r in rows
                 if r["design_point"] not in {x["design_point"] for x in frontier}]
    summary = {
        "pareto_fronts": fronts,
        "frontier": [r["design_point"] for r in frontier],
        "dominated": dominated,
        "recommendation": {
            "accuracy_preserving": accuracy_preserving["design_point"],
            "energy_minimal": energy_minimal["design_point"],
            "note": (
                "No single best design point: the choice is a budget decision "
                "along the frontier. The accuracy-preserving anchor "
                f"({accuracy_preserving['design_point']}) shows no measurable "
                "AUROC loss vs float (paired DeLong p=0.91) and is the safe "
                f"default. The energy-minimal point ({energy_minimal['design_point']}) "
                "is ~1.9x lower energy but is accuracy-FRAGILE across retraining "
                "(5-seed std 0.033, worst seed 0.710) — recommend only under a hard "
                "energy budget that can tolerate that variance. See "
                "algorithm/results/accuracy_validity_summary for the CIs."),
        },
        "metrics_by_design_point": by_name,
    }

    # R1: CfC vs LSTM at the same format (8b, 6b-LUT), same folded-MAC uarch
    with open(os.path.join(REPORTS, "ppa.json")) as f:
        all_rows = {r["design_point"]: r for r in json.load(f)}
    if "lstm_8b_lut" in all_rows and "dp2_8b_lut" in all_rows:
        cfc2, lst = all_rows["dp2_8b_lut"], all_rows["lstm_8b_lut"]
        summary["cfc_vs_lstm_8b"] = {
            "note": ("Controlled comparison: identical folded single-MAC "
                     "microarchitecture, H=16, 8-bit Q3.4, 6-bit LUT "
                     "nonlinearities, same MAC count and weight storage "
                     "(4 x [H, IN+H] projections each). Differences isolate "
                     "the cell equations: LSTM carries a second state word "
                     "(c), a third elementwise product, and a dependent "
                     "tanh(c') requiring a second elementwise pass."),
            "cfc_dp2": {k: cfc2[k] for k in
                        ("auroc", "cell_area_um2", "cells", "power_total_w",
                         "energy_nj_per_step", "cycles_per_step",
                         "latency_us_per_step")},
            "lstm": {k: lst[k] for k in
                     ("auroc", "cell_area_um2", "cells", "power_total_w",
                      "energy_nj_per_step", "cycles_per_step",
                      "latency_us_per_step")},
            "lstm_over_cfc": {
                "area": lst["cell_area_um2"] / cfc2["cell_area_um2"],
                "power": lst["power_total_w"] / cfc2["power_total_w"],
                "energy_per_step":
                    lst["energy_nj_per_step"] / cfc2["energy_nj_per_step"],
                "latency_per_step":
                    lst["latency_us_per_step"] / cfc2["latency_us_per_step"],
            },
        }
    with open(os.path.join(REPORTS, "pareto_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nPareto fronts:", json.dumps(fronts, indent=2))
    print(f"frontier: {summary['frontier']}  (dominated: {dominated})")
    print(f"accuracy-preserving: {accuracy_preserving['design_point']}  "
          f"energy-minimal: {energy_minimal['design_point']} (fragile)")


if __name__ == "__main__":
    main()
