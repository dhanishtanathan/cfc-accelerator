"""
duty_cycle_scenario.py — R5-8: put every power number next to a requirement.

Pure arithmetic over data already measured (hardware/reports/ppa.csv and the
per-group annotated tables in hardware/reports/power_<dp>.rpt). No new
simulation, no RTL, no re-measurement.

Scenarios (both from the paper's own benchmarks):
  * HAR wearable:  1 inference/s, 64 timesteps/inference.
  * ICU monitor:   1 inference/hour, 48 timesteps/inference (PhysioNet cadence).

For each design point we report, per scenario:
  - inference latency and duty cycle
  - active energy per inference
  - average power under TWO idle models:
      idle_clock_on : the design as built (no clock gating) — during idle the
                      clock tree + sequential clock-pin power keeps burning
                      (sequential + clock groups from the annotated report;
                      combinational assumed quiescent). This is the honest
                      baseline for R5-9's clock-gating argument.
      idle_gated    : idealized clock-gated/power-managed idle — leakage only.
  - energy/day and CR2032 coin-cell lifetime (225 mAh @ 3.0 V = 2430 J,
    converter losses ignored) under each idle model.

Leakage is the nom_tt_025C_1v80 annotated value. An ss-corner leakage number
would need a new STA pass and is deferred to Stage C (noted in output).

Outputs:
    hardware/reports/duty_cycle_scenario.json
    hardware/reports/duty_cycle_scenario.csv
"""

import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "..", "hardware", "reports")

CR2032_J = 0.225 * 3.0 * 3600.0          # 225 mAh @ 3.0 V = 2430 J
SCENARIOS = {
    "har_wearable_1hz": {"steps": 64, "period_s": 1.0},
    "icu_monitor_1_per_hour": {"steps": 48, "period_s": 3600.0},
}

GROUP_RE = re.compile(
    r"^(Sequential|Combinational|Clock)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)",
    re.M)


def workload_groups(dp):
    """Per-group totals (W) averaged over the per-sequence campaign.

    Preferred over the pooled power_<dp>.rpt, which for this build is
    pre-Stage-B and quarantined — reading it left the clock-on idle column NaN.
    """
    path = os.path.join(REPORTS, "power_workload.json")
    if not os.path.exists(path):
        return None
    for r in json.load(open(path)):
        if r["design_point"] != dp:
            continue
        if r.get("power_sequential_w") is None:
            return None
        return {"sequential": {"total": r["power_sequential_w"]},
                "clock": {"total": r["power_clock_w"]},
                "combinational": {"total": r.get("power_combinational_w", 0.0)}}
    return None


def annotated_groups(dp):
    """Per-group totals (W) from the activity-annotated section of power_<dp>.rpt."""
    wl = workload_groups(dp)
    if wl is not None:
        return wl
    path = os.path.join(REPORTS, f"power_{dp}.rpt")
    if not os.path.exists(path):
        return None
    text = open(path).read()
    anno = text.split("==== activity-annotated")[-1]
    groups = {}
    for m in GROUP_RE.finditer(anno):
        name, internal, switching, leakage, total = m.groups()
        groups[name.lower()] = {"internal": float(internal),
                                "switching": float(switching),
                                "leakage": float(leakage),
                                "total": float(total)}
    return groups or None


def main():
    rows_out = []
    with open(os.path.join(REPORTS, "ppa.csv")) as f:
        ppa = list(csv.DictReader(f))

    result = {"battery_J": CR2032_J,
              "idle_models": {
                  "idle_clock_on": "no clock gating (as built): sequential+clock groups keep burning",
                  "idle_gated": "idealized gated idle: leakage only"},
              "corner": "nom_tt_025C_1v80 (ss-corner leakage deferred to Stage C)",
              "design_points": {}}

    for r in ppa:
        dp = r["design_point"]
        if not r.get("power_leakage_w"):
            continue  # LSTM row lacks the group split; scenario is for the CfC points
        p_active = float(r["power_total_w"])
        leak = float(r["power_leakage_w"])
        clk_ns = float(r["clock_ns"])
        # float, not int: M4 elision makes cycles/step data-dependent, so this
        # is a measured mean (e.g. 1761.32) rather than the old fixed 1811
        cps = float(r["cycles_per_step"])
        g = annotated_groups(dp)
        idle_on = (g["sequential"]["total"] + g["clock"]["total"]) if g else None

        entry = {"p_active_w": p_active, "p_leakage_w": leak,
                 "p_idle_clock_on_w": idle_on,
                 "leakage_pct_of_active": 100.0 * leak / p_active,
                 "scenarios": {}}

        for sname, sc in SCENARIOS.items():
            t_inf = sc["steps"] * cps * clk_ns * 1e-9        # s
            duty = t_inf / sc["period_s"]
            e_inf = p_active * t_inf                          # J
            p_avg_gated = p_active * duty + leak * (1 - duty)
            p_avg_on = (p_active * duty + idle_on * (1 - duty)) if idle_on else None
            day = 86400.0
            entry["scenarios"][sname] = {
                "t_inference_ms": t_inf * 1e3,
                "duty_cycle_pct": duty * 100.0,
                "energy_per_inference_uj": e_inf * 1e6,
                "p_avg_gated_uw": p_avg_gated * 1e6,
                "p_avg_clock_on_uw": p_avg_on * 1e6 if p_avg_on else None,
                "energy_per_day_gated_j": p_avg_gated * day,
                "energy_per_day_clock_on_j": p_avg_on * day if p_avg_on else None,
                "cr2032_days_gated": CR2032_J / (p_avg_gated * day),
                "cr2032_days_clock_on": CR2032_J / (p_avg_on * day) if p_avg_on else None,
            }
            rows_out.append({"design_point": dp, "scenario": sname,
                             **{k: (round(v, 6) if isinstance(v, float) else v)
                                for k, v in entry["scenarios"][sname].items()}})
        result["design_points"][dp] = entry

    with open(os.path.join(REPORTS, "duty_cycle_scenario.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(REPORTS, "duty_cycle_scenario.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)

    for sname in SCENARIOS:
        print(f"\n=== {sname} ===")
        print(f"{'dp':14s} {'t_inf ms':>9s} {'duty %':>8s} {'E/inf uJ':>9s} "
              f"{'Pavg gated uW':>14s} {'Pavg clk-on uW':>15s} "
              f"{'CR2032 gated':>13s} {'CR2032 clk-on':>14s}")
        for dp, e in result["design_points"].items():
            s = e["scenarios"][sname]

            def fmt_days(d):
                return "-" if d is None else (f"{d/365:.1f} y" if d > 730 else f"{d:.0f} d")
            print(f"{dp:14s} {s['t_inference_ms']:9.2f} {s['duty_cycle_pct']:8.3f} "
                  f"{s['energy_per_inference_uj']:9.1f} {s['p_avg_gated_uw']:14.2f} "
                  f"{s['p_avg_clock_on_uw'] or float('nan'):15.2f} "
                  f"{fmt_days(s['cr2032_days_gated']):>13s} "
                  f"{fmt_days(s['cr2032_days_clock_on']):>14s}")
    print("\nWrote hardware/reports/duty_cycle_scenario.{json,csv}")


if __name__ == "__main__":
    main()
