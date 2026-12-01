#!/usr/bin/env python3
"""
gen_iso_configs.py — R5-5 / CHANGES.md S5: iso-frequency config generation.

Energy/step = P x cycles x T_clk, and T_clk currently varies 48 -> 25 ns by an
unstated procedure, with worst slack spreading +0.57 to +4.18 ns. Part of every
energy ratio is therefore "how hard each point was pushed", not precision.

This emits a parallel set of configs at ONE common period (48 ns, the slowest
point's period, so every design closes) into
hardware/configs/<dp>_iso48/config.json. Running those gives the matched-
frequency energy column that sits beside the per-point-optimal one.

Usage:
    python scripts/gen_iso_configs.py            # write the configs
    bash scripts/run_openlane.sh dp2_8b_lut_iso48 ...
"""

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(ROOT, "hardware", "configs")

ISO_PERIOD = 48          # ns — dp1/dp6's period; the slowest, so all close
POINTS = ["dp1_16b_lut", "dp2_8b_lut", "dp3_8b_pwl", "dp4_4b_pwl",
          "dp5_4b_lut", "dp6_16b_pwl", "lstm_8b_lut"]


def main():
    written = []
    for dp in POINTS:
        src = os.path.join(CONFIGS, dp, "config.json")
        with open(src) as f:
            cfg = json.load(f)
        if cfg["CLOCK_PERIOD"] == ISO_PERIOD:
            # already at the iso period — the per-point run IS the iso run
            print(f"{dp}: already at {ISO_PERIOD} ns, no separate iso run needed")
            continue
        cfg["CLOCK_PERIOD"] = ISO_PERIOD
        dst_dir = os.path.join(CONFIGS, f"{dp}_iso48")
        os.makedirs(dst_dir, exist_ok=True)
        with open(os.path.join(dst_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=4)
            f.write("\n")
        written.append(f"{dp}_iso48")
        print(f"{dp}: wrote {dp}_iso48 at {ISO_PERIOD} ns "
              f"(was {json.load(open(src))['CLOCK_PERIOD']} ns)")

    if written:
        print("\nRun them with:\n  bash scripts/run_openlane.sh " +
              " ".join(written))
        print("then: bash scripts/collect_runs.sh && "
              "python scripts/scrape_ppa.py")


if __name__ == "__main__":
    main()
