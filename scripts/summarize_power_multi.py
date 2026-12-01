"""
summarize_power_multi.py — R3: workload power spread from the per-sequence
activity reports (hardware/reports/power_multi_<dp>.rpt, produced by
run_gl_power_multi.sh).

Writes hardware/reports/power_workload.{csv,json}:
    per design point: vectorless total, per-sequence annotated totals,
    mean / std / min / max total power, and energy/step mean +/- spread
    at the design point's signoff clock.

CYCLE COUNT — CHANGED 2026-08-15. M4 gate-rail elision (rtl/src/cfc_cell.v:
249-282) skips a tanh projection's MAC cycles when its gate is railed, so the
folded schedule is DATA-DEPENDENT and the former fixed 1811 cycles/step is an
un-elided worst case, not a measurement. Gate-level simlogs show the spread
directly (0% on the LSTM, which has no elision; up to 6.6% on dp3), and
scripts/measure_cycles.py measures the real per-sequence count, validated
sequence-by-sequence against those same gate-level runs.

Energy is therefore now computed per sequence as P_seq * cycles_seq * T_clk,
pairing each sequence's watts with its own latency. The worst-case figure is
retained alongside it as *_worstcase so the two can be compared and so nothing
silently changes meaning. If cycles_measured.json is missing a design point,
that point falls back to the worst-case constant and is flagged in
`cycles_source` — it is never silently treated as measured.
"""

import csv
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "hardware", "reports")

#            name           clock_ns  cycles/step (un-elided worst case)
CYC_CFC = 4 * 16 * (12 + 16) + 16 + 3          # 1811 (folded-MAC schedule)
CYC_LSTM = 4 * 16 * (12 + 16) + 2 * 16 + 3     # 1827 (second elementwise pass)
DPS = [
    ("dp1_16b_lut", 48.0, CYC_CFC),
    ("dp2_8b_lut", 32.0, CYC_CFC),
    ("dp3_8b_pwl", 33.0, CYC_CFC),
    ("dp4_4b_pwl", 25.0, CYC_CFC),
    # R5-3 completed the precision x nonlinearity cross; R5-9 added the paired
    # ungated control. All three were missing here, so their power was measured
    # and then silently dropped from power_workload.{csv,json}.
    ("dp5_4b_lut", 25.0, CYC_CFC),
    ("dp6_16b_pwl", 48.0, CYC_CFC),
    ("dp2_8b_lut_ungated", 32.0, CYC_CFC),
    # R5-5: dp2 re-closed at the common 48 ns period. Same RTL and weights as
    # dp2_8b_lut, so the schedule is identical; only the timing constraint (and
    # therefore the netlist the tool produced) differs.
    ("dp2_8b_lut_iso48", 48.0, CYC_CFC),
    ("lstm_8b_lut", 32.0, CYC_LSTM),
]

TOTAL_RE = re.compile(
    r"^Total\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)", re.M)
SEQIDX_RE = re.compile(r"seq(\d+)\.vcd")
# per-group rows, needed for the duty-cycled idle scenario (R5-8): with the
# clock free-running, idle power is the sequential + clock groups
GROUP_RE = re.compile(
    r"^(Sequential|Combinational|Clock|Macro|Pad)\s+"
    r"([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)\s+([\d.e+-]+)", re.M)


def groups_per_section(text, start, end):
    """{group: total_W} within one report section."""
    return {m.group(1).lower(): float(m.group(5))
            for m in GROUP_RE.finditer(text[start:end])}


def load_measured_cycles():
    """{dp: {seq_index: cycles_per_step}} from measure_cycles.py, or {}."""
    path = os.path.join(REPORTS, "cycles_measured.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for dp, rec in raw.items():
        if "error" in rec or "per_sequence_cycles_per_step" not in rec:
            continue
        if rec.get("n_mismatched_vs_gl", 0):
            print(f"-- {dp}: cycles disagree with the gate-level run "
                  f"({rec['n_mismatched_vs_gl']} seq) — refusing to use them")
            continue
        out[dp] = {i: c for i, c in
                   enumerate(rec["per_sequence_cycles_per_step"])}
    return out


def totals_per_section(text):
    """[(header, {internal, switching, leakage, total, groups}), ...]."""
    heads = [(m.start(), m.group(0).strip())
             for m in re.finditer(r"^==== .*$", text, re.M)]
    out = []
    for i, (pos, head) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
        m = TOTAL_RE.search(text, pos, end)
        if m:
            rec = dict(zip(("internal", "switching", "leakage", "total"),
                           (float(g) for g in m.groups())))
            rec["groups"] = groups_per_section(text, pos, end)
            out.append((head, rec))
    return out


def main():
    measured = load_measured_cycles()
    rows = []
    for dp, clk_ns, cyc_worst in DPS:
        path = os.path.join(REPORTS, f"power_multi_{dp}.rpt")
        if not os.path.exists(path):
            print(f"-- {dp}: no report, skipping")
            continue
        with open(path) as f:
            sections = totals_per_section(f.read())

        # pair each sequence's power with that same sequence's cycle count,
        # keyed on the index in the section header rather than file order
        seq, comp = [], []
        for h, p in sections:
            if not h.startswith("==== seq "):
                continue
            m = SEQIDX_RE.search(h)
            seq.append((int(m.group(1)) if m else len(seq), p["total"]))
            comp.append(p)
        n = len(seq)
        if n == 0:                       # report exists but mid-write / empty
            print(f"-- {dp}: report has 0 sequence sections yet, skipping")
            continue
        vectorless = next(p["total"] for h, p in sections if "vectorless" in h)

        cyc_map = measured.get(dp)
        if cyc_map and all(k in cyc_map for k, _ in seq):
            cycles = [cyc_map[k] for k, _ in seq]
            src = "measured"
        else:
            cycles = [float(cyc_worst)] * n
            src = "worstcase_constant"
            print(f"-- {dp}: no measured cycles, falling back to "
                  f"{cyc_worst} cycles/step (worst case)")

        seq_p = [p for _, p in seq]
        mean = sum(seq_p) / n
        var = (sum((p - mean) ** 2 for p in seq_p) / (n - 1)) if n > 1 else 0.0
        cyc_mean = sum(cycles) / n
        lat_us = cyc_mean * clk_ns * 1e-3
        # P(W) * t(ns) = nJ, paired per sequence
        e_seq = [p * c * clk_ns for p, c in zip(seq_p, cycles)]
        e_mean = sum(e_seq) / n
        e_worst = mean * cyc_worst * clk_ns

        rows.append({
            "design_point": dp, "n_sequences": n, "clock_ns": clk_ns,
            "cycles_per_step": cyc_mean,
            "cycles_per_step_min": min(cycles),
            "cycles_per_step_max": max(cycles),
            "cycles_per_step_worstcase": cyc_worst,
            "cycles_source": src,
            "latency_us_per_step": lat_us,
            "power_mean_w": mean, "power_std_w": var ** 0.5,
            "power_min_w": min(seq_p), "power_max_w": max(seq_p),
            "power_vectorless_tt_w": vectorless,
            # internal/switching/leakage split, averaged over the same
            # sequences. scrape_ppa.py used to take these from the pooled
            # power_<dp>.rpt, which no longer exists for this build (those
            # reports were quarantined as stale pre-Stage-B), leaving the
            # columns empty and crashing duty_cycle_scenario.py on an empty
            # row set. They come from the per-sequence reports now.
            "power_internal_w": sum(c["internal"] for c in comp) / n,
            "power_switching_w": sum(c["switching"] for c in comp) / n,
            "power_leakage_w": sum(c["leakage"] for c in comp) / n,
            # sequential + clock groups: idle power with the clock left running
            # (R5-8's un-gated idle scenario)
            "power_sequential_w": sum(
                c["groups"].get("sequential", 0.0) for c in comp) / n,
            "power_clock_w": sum(
                c["groups"].get("clock", 0.0) for c in comp) / n,
            "power_combinational_w": sum(
                c["groups"].get("combinational", 0.0) for c in comp) / n,
            "energy_mean_nj_per_step": e_mean,
            "energy_min_nj_per_step": min(e_seq),
            "energy_max_nj_per_step": max(e_seq),
            "energy_mean_nj_per_step_worstcase": e_worst,
            "per_sequence_w": seq_p,
            "per_sequence_cycles_per_step": cycles,
        })
        elide = 100.0 * (cyc_worst - cyc_mean) / cyc_worst
        print(f"{dp:20s} n={n:2d}  mean={mean*1e3:7.3f} mW  "
              f"std={var**0.5*1e3:6.3f}  cyc={cyc_mean:7.1f} ({src[:8]}, "
              f"-{elide:.2f}% vs worst)  E={e_mean:7.1f} nJ "
              f"(worst {e_worst:7.1f})")

    if not rows:
        raise SystemExit("no power_multi_*.rpt reports found")
    with open(os.path.join(REPORTS, "power_workload.json"), "w") as f:
        json.dump(rows, f, indent=2)
    drop = ("per_sequence_w", "per_sequence_cycles_per_step")
    flat = [{k: v for k, v in r.items() if k not in drop} for r in rows]
    with open(os.path.join(REPORTS, "power_workload.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
        w.writeheader()
        w.writerows(flat)
    print(f"\nwrote hardware/reports/power_workload.csv and .json ({len(rows)} dps)")

    have = {r["design_point"] for r in rows}
    missing = [d for d, _, _ in DPS if d not in have]
    if missing:
        print(f"NOT YET MEASURED: {', '.join(missing)}")


if __name__ == "__main__":
    main()
