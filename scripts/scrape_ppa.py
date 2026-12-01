"""
scrape_ppa.py — Phase 5/R1/R3: extract post-layout PPA per design point.

Reads each OpenLane run's final metrics (hardware/runs/<dp>/ppa/final/metrics.json)
and the activity-driven power reports, joins with the accuracy tables, and
writes hardware/reports/ppa.csv / ppa.json.

Power provenance (power_total_w and the energy figure derive from the first):
    power_total_w            activity-annotated @ nom_tt_025C_1v80  <- headline
                             R3: mean over N reference sequences measured
                             INDIVIDUALLY (power_workload.json, produced by
                             run_gl_power_multi.sh) with std/min/max columns;
                             falls back to the pooled 2-seq report otherwise.
    power_vectorless_tt_w    vectorless @ same corner (estimation-gap evidence)
    power_vectorless_ff_w    OpenLane flow metric (vectorless @ max_ff_n40C_1v95)

Rows: the four frozen CfC design points + the R1 LSTM hardware baseline
(same folded single-MAC microarchitecture, dp2 format). LSTM accuracy comes
from results/lstm_quantized.json; its elementwise phase takes one extra pass:
    cycles/step  CfC:  4*H*(IN+H) +   H + 3   = 1811
                 LSTM: 4*H*(IN+H) + 2*H + 3   = 1827

CYCLE COUNT — CHANGED 2026-08-15. Those closed forms are CEILINGS for the CfC
points: M4 gate-rail elision (rtl/src/cfc_cell.v:249-282) skips a tanh
projection's MAC cycles when its gate is railed, so the schedule is
data-dependent. Measured means are 1809 (dp2), 1761 (dp3), 1749 (dp5) and 1729
(dp4) against the 1811 ceiling; the LSTM has no elision and sits at exactly
1827. latency_us_per_step and energy_nj_per_step now use the measured value
from hardware/reports/cycles_measured.json (scripts/measure_cycles.py, each
sequence validated against its gate-level run), with the ceiling retained in
the *_worstcase columns and the choice recorded in cycles_source.
"""

import os
import json
import csv
import glob
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "hardware", "runs")
REPORTS = os.path.join(ROOT, "hardware", "reports")
SWEEP = os.path.join(ROOT, "algorithm", "results", "phase2_sweep.json")
LSTM_ACC = os.path.join(ROOT, "algorithm", "results", "lstm_quantized.json")
VEC = os.path.join(ROOT, "rtl", "tb", "vectors")

DPS = ["dp1_16b_lut", "dp2_8b_lut", "dp3_8b_pwl", "dp4_4b_pwl",
       "dp5_4b_lut", "dp6_16b_pwl", "lstm_8b_lut", "dp2_8b_lut_ungated",
       "dp2_8b_lut_iso48"]

# design points that reuse another point's vectors/accuracy (flow variants):
# the ungated control differs only in USE_LIGHTER, the iso48 build only in its
# 48 ns timing constraint. Same RTL, same weights, same accuracy.
ALIAS = {"dp2_8b_lut_ungated": "dp2_8b_lut",
         "dp2_8b_lut_iso48": "dp2_8b_lut"}


def load_cycles_measured():
    """{dp: record} from measure_cycles.py; {} if it has not been run.

    Records whose per-sequence cycle counts disagreed with the gate-level runs
    are dropped, so a failed validation falls back to the ceiling rather than
    poisoning the table.
    """
    path = os.path.join(REPORTS, "cycles_measured.json")
    if not os.path.exists(path):
        print("-- no cycles_measured.json; using worst-case cycle ceilings")
        return {}
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for dp, rec in raw.items():
        if "error" in rec:
            continue
        if rec.get("n_mismatched_vs_gl", 0):
            print(f"-- {dp}: measured cycles disagree with the gate-level run "
                  f"({rec['n_mismatched_vs_gl']} seq) — using the ceiling")
            continue
        out[dp] = rec
    return out


cycles_measured = load_cycles_measured()


def pick(metrics, *keys):
    """First present, non-None metric among keys (supports corner-suffixed)."""
    for k in keys:
        if k in metrics and metrics[k] is not None:
            return metrics[k]
        for mk in metrics:  # corner-qualified variants like key__corner:...
            if mk.startswith(k + "__corner") and metrics[mk] is not None:
                return metrics[mk]
    return None


def parse_power_report(path):
    """Both report_power totals from a run_gl_power.sh report."""
    with open(path) as f:
        text = f.read()
    out = {}
    m = re.search(r"Annotated (\d+) pin activities", text)
    out["annotated_pins"] = int(m.group(1)) if m else None
    for key, header in (("vectorless_tt", "==== vectorless"),
                        ("activity_tt", "==== activity-annotated")):
        sec = text[text.index(header):]
        tot = re.search(r"^Total\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)"
                        r"\s+([\d.e+-]+)", sec, re.M)
        out[key] = dict(zip(("internal", "switching", "leakage", "total"),
                            (float(g) for g in tot.groups())))
    return out


def load_workload():
    """R3 per-sequence workload power, if run_gl_power_multi.sh has run."""
    path = os.path.join(REPORTS, "power_workload.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {r["design_point"]: r for r in json.load(f)}


def main():
    os.makedirs(REPORTS, exist_ok=True)
    with open(SWEEP) as f:
        acc = {r["design_point"]: r for r in json.load(f)["rows"]}
    if os.path.exists(LSTM_ACC):
        with open(LSTM_ACC) as f:
            acc["lstm_8b_lut"] = json.load(f)
    workload = load_workload()

    rows = []
    for dp in DPS:
        mpaths = sorted(glob.glob(os.path.join(RUNS, dp, "ppa", "final", "metrics.json")))
        if not mpaths:  # fall back to the last step's state_out metrics
            mpaths = sorted(glob.glob(os.path.join(RUNS, dp, "ppa", "*", "state_out.json")))
        if not mpaths:
            print(f"!! no metrics for {dp} — run incomplete?")
            continue
        with open(mpaths[-1]) as f:
            m = json.load(f)
        m = m.get("metrics", m)

        with open(os.path.join(ROOT, "hardware", "configs", dp, "config.json")) as f:
            clk_ns = float(json.load(f)["CLOCK_PERIOD"])
        ws = pick(m, "timing__setup__ws")           # worst setup slack, ns
        area_um2 = pick(m, "design__instance__area")
        die_um2 = pick(m, "design__die__area")
        power_ff_w = pick(m, "power__total")        # flow metric: vectorless @ ff
        cells = pick(m, "design__instance__count")

        base_dp = ALIAS.get(dp, dp)
        meta_path = os.path.join(VEC, base_dp, "meta.json")
        with open(meta_path) as f:
            info = json.load(f)
        H, IN = info["hidden_size"], info["input_size"]
        is_lstm = info.get("cell") == "lstm"
        cycles_worst = 4 * H * (IN + H) + (2 * H if is_lstm else H) + 3
        # M4 elision makes the schedule data-dependent, so the closed form
        # above is a ceiling. measure_cycles.py measures the real mean per
        # design point (validated per sequence against the gate-level runs);
        # fall back to the ceiling only when that measurement is absent, and
        # record which was used in cycles_source.
        mc = cycles_measured.get(dp)
        if mc and "cycles_per_step_mean" in mc:
            cycles = mc["cycles_per_step_mean"]
            cycles_source = "measured"
        else:
            cycles = float(cycles_worst)
            cycles_source = "worstcase_constant"

        # ---- power: R3 per-sequence workload (preferred) or pooled report ----
        # NOTE: power entries keyed by the dp's own name — a stale entry from a
        # previous build is better than crashing, but power_workload.json must
        # be regenerated after any RTL change for these numbers to be current.
        pw_spread = {}
        wl = workload.get(dp)
        prpt = os.path.join(REPORTS, f"power_{dp}.rpt")
        if wl:
            power_w = wl["power_mean_w"]
            vect_tt = wl["power_vectorless_tt_w"]
            pw_int = pw_sw = pw_lk = ann_pins = None
            pw_spread = {
                "power_std_w": wl["power_std_w"],
                "power_min_w": wl["power_min_w"],
                "power_max_w": wl["power_max_w"],
                "power_n_sequences": wl["n_sequences"],
            }
            # component split from the per-sequence campaign (preferred): the
            # pooled power_<dp>.rpt is pre-Stage-B for this build and was
            # quarantined, so relying on it left these columns empty and broke
            # duty_cycle_scenario.py, which needs leakage.
            pw_int = wl.get("power_internal_w")
            pw_sw = wl.get("power_switching_w")
            pw_lk = wl.get("power_leakage_w")
            if os.path.exists(prpt):
                pw = parse_power_report(prpt)
                if pw_int is None:
                    pw_int = pw["activity_tt"]["internal"]
                    pw_sw = pw["activity_tt"]["switching"]
                    pw_lk = pw["activity_tt"]["leakage"]
                ann_pins = pw["annotated_pins"]
        elif os.path.exists(prpt):
            pw = parse_power_report(prpt)
            power_w = pw["activity_tt"]["total"]
            vect_tt = pw["vectorless_tt"]["total"]
            pw_int = pw["activity_tt"]["internal"]
            pw_sw = pw["activity_tt"]["switching"]
            pw_lk = pw["activity_tt"]["leakage"]
            ann_pins = pw["annotated_pins"]
            pw_spread = {"power_std_w": None, "power_min_w": None,
                         "power_max_w": None, "power_n_sequences": 2}
        else:
            print(f"!! no activity power for {dp} yet "
                  "(run scripts/run_gl_power_multi.sh) — emitting area/timing "
                  "row with power fields empty")
            power_w = vect_tt = pw_int = pw_sw = pw_lk = ann_pins = None
            pw_spread = {"power_std_w": None, "power_min_w": None,
                         "power_max_w": None, "power_n_sequences": 0}

        drc = pick(m, "route__drc_errors", "magic__drc_error__count")
        lvs = pick(m, "design__lvs_error__count", "design__lvs_errors__count")
        hold_vio = pick(m, "timing__hold_vio__count")
        setup_vio = pick(m, "timing__setup_vio__count")

        # S5: positive slack means 1/T_clk is a TARGET frequency, not f_max.
        # fmax_est is 1/(T-ws), an estimate of achievable frequency.
        f_target = 1e3 / clk_ns
        fmax_est = 1e3 / (clk_ns - ws) if ws is not None else None   # MHz
        lat_us = cycles * clk_ns * 1e-3
        energy_nj = (power_w * lat_us * 1e3) if power_w is not None else None
        # the un-elided ceiling, kept alongside so the M4 saving is visible and
        # so no figure silently changes meaning between builds
        lat_us_worst = cycles_worst * clk_ns * 1e-3
        energy_nj_worst = ((power_w * lat_us_worst * 1e3)
                           if power_w is not None else None)

        rows.append({
            "design_point": dp, "cell": "lstm" if is_lstm else "cfc",
            "W": info["W"], "F": info["F"], "nonlin": info["nonlin"],
            "auroc": acc[base_dp]["auroc"],
            "balanced_accuracy": acc[base_dp]["balanced_accuracy"],
            "clock_ns": clk_ns, "worst_slack_ns": ws,
            "f_target_mhz": f_target, "fmax_est_mhz": fmax_est,
            "cell_area_um2": area_um2, "die_area_um2": die_um2, "cells": cells,
            "power_total_w": power_w,
            **pw_spread,
            "power_internal_w": pw_int,
            "power_switching_w": pw_sw,
            "power_leakage_w": pw_lk,
            "power_vectorless_tt_w": vect_tt,
            "power_vectorless_ff_w": power_ff_w,
            "power_annotated_pins": ann_pins,
            "cycles_per_step": cycles, "latency_us_per_step": lat_us,
            "energy_nj_per_step": energy_nj,
            "cycles_source": cycles_source,
            "cycles_per_step_worstcase": cycles_worst,
            "latency_us_per_step_worstcase": lat_us_worst,
            "energy_nj_per_step_worstcase": energy_nj_worst,
            "setup_violations": setup_vio, "hold_violations": hold_vio,
            "drc_errors": drc, "lvs_errors": lvs,
        })
        print(f"{dp}: area={area_um2} um2  power={power_w} W  ws={ws} ns  "
              f"drc={drc} lvs={lvs}")

    if not rows:
        raise SystemExit("no completed runs found")
    with open(os.path.join(REPORTS, "ppa.json"), "w") as f:
        json.dump(rows, f, indent=2)
    with open(os.path.join(REPORTS, "ppa.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote hardware/reports/ppa.csv and ppa.json ({len(rows)} design points)")


if __name__ == "__main__":
    main()
