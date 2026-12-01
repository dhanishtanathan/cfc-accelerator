"""
measure_cycles.py — measure the REAL per-timestep cycle count per sequence.

M4 gate-rail elision (rtl/src/cfc_cell.v:249-282) skips a tanh projection's
MAC cycles when its gate is railed, so the folded schedule is data-dependent.
summarize_power_multi.py:21 and scrape_ppa.py:20 still assume a fixed 1811
cycles/step, which turns every derived latency, energy/step and Gop/s/mW
figure into an un-elided worst-case bound rather than a measurement.

This runs rtl/tb/tb_cycles.v — the behavioral RTL, reproducing tb_gl_power.v's
stimulus exactly — once per (design point, sequence), and records the simulated
span of the same window the power VCD covers.

VALIDATION: for every sequence, the RTL run's total simulated time must equal
the "$finish called at" timestamp in that sequence's gate-level simlog. The FSM
is bit-exact between RTL and post-layout netlist, so any mismatch means this
measurement has drifted from what was actually powered and MUST NOT be used.
Mismatches are reported and the sequence is marked invalid.

Writes hardware/reports/cycles_measured.json.
Usage: python scripts/measure_cycles.py [design_point ...]
"""

import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(ROOT, "rtl")
REPORTS = os.path.join(ROOT, "hardware", "reports")
MULTI = os.path.join(ROOT, "hardware", "runs", "gl_power", "multi")
NSTEP = 48
NSEQ = 16

#     name                  top                    W  period vecdir        lstm
DPS = [
    ("dp2_8b_lut",         "cfc_top_dp2_8b_lut",   8, 32.0, "dp2_8b_lut",  False),
    ("dp3_8b_pwl",         "cfc_top_dp3_8b_pwl",   8, 33.0, "dp3_8b_pwl",  False),
    ("dp4_4b_pwl",         "cfc_top_dp4_4b_pwl",   4, 25.0, "dp4_4b_pwl",  False),
    ("dp5_4b_lut",         "cfc_top_dp5_4b_lut",   4, 25.0, "dp5_4b_lut",  False),
    ("dp1_16b_lut",        "cfc_top_dp1_16b_lut", 16, 48.0, "dp1_16b_lut", False),
    ("dp6_16b_pwl",        "cfc_top_dp6_16b_pwl", 16, 48.0, "dp6_16b_pwl", False),
    ("lstm_8b_lut",        "lstm_top_8b_lut",      8, 32.0, "lstm_8b_lut", True),
    # dp2_8b_lut_ungated is the SAME RTL as dp2_8b_lut — clock gating is a
    # synthesis transform, so its schedule is identical by construction. The
    # gate-level simlogs confirm it: both reproduce the same 9-value
    # distribution of finish times across the 16 sequences.
    ("dp2_8b_lut_ungated", "cfc_top_dp2_8b_lut",   8, 32.0, "dp2_8b_lut",  False),
    # R5-5 iso-frequency build of dp2: identical RTL, 48 ns constraint. Measured
    # separately so its cycle counts are validated against its OWN gate-level
    # runs rather than assumed equal to dp2's.
    ("dp2_8b_lut_iso48",   "cfc_top_dp2_8b_lut",   8, 48.0, "dp2_8b_lut",  False),
]

CYC_RE = re.compile(
    r"CYCLES seq=(\d+) window_ns=([\d.]+) cycles=([\d.]+) cycles_per_step=([\d.]+)")
TOTAL_RE = re.compile(r"CYCLES_TOTAL_NS ([\d.]+)")
FINISH_RE = re.compile(r"finish called at (\d+)")


def gl_finish_ps(dp, k):
    """The gate-level sim's end time for this sequence, or None if not banked."""
    path = os.path.join(MULTI, dp, f"seq{k}.simlog")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        m = FINISH_RE.search(f.read())
    return int(m.group(1)) if m else None


def run_one(args):
    dp, top, w, period, vecdir, is_lstm, k = args
    cell = "src/lstm_cell.v" if is_lstm else "src/cfc_cell.v"
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "tb.vvp")
        cmd = [
            "iverilog", "-g2012", "-o", out,
            f"-DGL_TOP={top}", f"-DGL_W={w}", "-DGL_IN=12", "-DGL_H=16",
            f"-DGL_PERIOD={period}",
            f'-DGL_WDIR="{os.path.join(RTL, "tb", "vectors", vecdir)}"',
            "-DGL_NSEQ=1", f"-DGL_NSTEP={NSTEP}", f"-DGL_SEQ0={k}",
        ]
        if is_lstm:
            cmd.append("-DGL_LSTM")
        cmd += [cell, f"src/generated/{top}.v", "tb/tb_cycles.v"]
        c = subprocess.run(cmd, cwd=RTL, capture_output=True, text=True)
        if c.returncode != 0:
            return dp, k, {"error": "compile failed: " + c.stderr.strip()[:400]}
        r = subprocess.run(["vvp", out], cwd=RTL, capture_output=True, text=True)

    m = CYC_RE.search(r.stdout)
    mt = TOTAL_RE.search(r.stdout)
    if not m or not mt:
        return dp, k, {"error": "no CYCLES line: " + r.stdout.strip()[:400]}

    total_ns = float(mt.group(1))
    rec = {
        "window_ns": float(m.group(2)),
        "cycles": float(m.group(3)),
        "cycles_per_step": float(m.group(4)),
        "rtl_total_ns": total_ns,
    }
    # ---- validation against the gate-level run that was actually powered ----
    gl_ps = gl_finish_ps(dp, k)
    if gl_ps is None:
        rec["validated"] = None          # sequence not banked (yet)
    else:
        rec["gl_total_ns"] = gl_ps / 1000.0
        rec["validated"] = abs(total_ns - gl_ps / 1000.0) < 1e-6
    return dp, k, rec


def main():
    want = sys.argv[1:]
    dps = [d for d in DPS if not want or d[0] in want]
    jobs = [(*d, k) for d in dps for k in range(NSEQ)]
    print(f"running {len(jobs)} RTL sims ({len(dps)} design points x {NSEQ} seqs)")

    results = {d[0]: {} for d in dps}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for dp, k, rec in ex.map(run_one, jobs):
            results[dp][k] = rec

    out, bad = {}, 0
    for dp, _, _, period, _, _ in dps:
        recs = [results[dp][k] for k in sorted(results[dp])]
        errs = [r for r in recs if "error" in r]
        good = [r for r in recs if "error" not in r]
        unval = [r for r in good if r.get("validated") is False]
        noval = [r for r in good if r.get("validated") is None]
        bad += len(errs) + len(unval)

        if not good:
            print(f"{dp:20s} ALL FAILED: {errs[0]['error'][:120]}")
            out[dp] = {"error": errs[0]["error"]}
            continue

        cps = [r["cycles_per_step"] for r in good]
        mean = sum(cps) / len(cps)
        out[dp] = {
            "clock_ns": period,
            "n_sequences": len(good),
            "cycles_per_step_mean": mean,
            "cycles_per_step_min": min(cps),
            "cycles_per_step_max": max(cps),
            "latency_us_per_step_mean": mean * period * 1e-3,
            "per_sequence_cycles_per_step": cps,
            "n_validated_against_gl": sum(
                1 for r in good if r.get("validated") is True),
            "n_mismatched_vs_gl": len(unval),
            "n_not_yet_banked": len(noval),
        }
        flag = ""
        if unval:
            flag = f"  !! {len(unval)} MISMATCH vs gate-level"
        elif noval:
            flag = f"  ({len(noval)} not banked, unvalidated)"
        print(f"{dp:20s} mean={mean:8.2f}  min={min(cps):8.2f}  "
              f"max={max(cps):8.2f}  spread={100*(max(cps)-min(cps))/max(cps):5.2f}%"
              f"{flag}")

    os.makedirs(REPORTS, exist_ok=True)
    path = os.path.join(REPORTS, "cycles_measured.json")
    # MERGE, never overwrite: running this for a single design point used to
    # replace the whole file, silently dropping every other point's measured
    # cycles. scrape_ppa.py would then fall back to the 1811 worst-case ceiling
    # for those points without anything looking wrong.
    merged = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                merged = json.load(f)
        except (OSError, ValueError):
            merged = {}
    kept = [k for k in merged if k not in out]
    merged.update(out)
    if kept:
        print(f"kept existing measurements for: {', '.join(sorted(kept))}")
    with open(path, "w") as f:
        json.dump(merged, f, indent=2)
    print(f"\nwrote {os.path.relpath(path, ROOT)}")
    if bad:
        raise SystemExit(f"{bad} sequence(s) failed or disagreed with the "
                         f"gate-level run — do NOT use these numbers")


if __name__ == "__main__":
    main()
