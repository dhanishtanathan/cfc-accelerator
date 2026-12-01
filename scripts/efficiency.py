#!/usr/bin/env python3
"""
efficiency.py — R5-12 / CHANGES.md B4: compute the efficiency figures a
hardware reviewer will compute anyway, plus an MCU energy reference.

Two things, both from data already in hardware/reports/ppa.csv:

1. Throughput efficiency per design point:
     MACs/step = 4 projections * H * (IN+H) + readout H*K
     Gop/s     = 2 * MACs / latency         (1 MAC = 2 ops, the usual convention)
     Gop/s/mW  = Gop/s / power_mW
     pJ/MAC    = energy_per_step_pJ / MACs
   Reported honestly next to Chipmunk's 3.08 Gop/s/mW (65 nm, parallel) with
   the technology and architecture caveats stated, not hidden.

2. A Cortex-M4 / M55 energy-per-inference reference for the SAME 1873-parameter
   model over the same 48-step sequence, from published cycle costs:
     - CMSIS-NN 8-bit MAC on Cortex-M4 (DSP SIMD, __SMLAD): ~0.25 cycles/MAC
       for well-blocked GEMM; the CfC cell's small matrices (16x28) block
       poorly, so a 2x derating (0.5 cycles/MAC) is used and stated.
     - Cortex-M55 with Helium: ~0.125 cycles/MAC nominal, same 2x derating.
     - Energy per cycle from vendor active-current figures at typical Vdd.
   Every constant is listed in MCU_REF below with its source so a reviewer can
   substitute their own.

Output: hardware/reports/efficiency.{json,csv} (+ console table).
"""

import os
import csv
import json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "hardware", "reports")

IN_FEATURES = 12
H = 16
K_OUT = 1
N_STEPS = 48

# MCU reference constants — each with its basis, all editable in one place.
MCU_REF = {
    "cortex_m4_stm32l4": {
        "name": "Cortex-M4F @80 MHz (STM32L476, 1.8 V)",
        "cycles_per_mac": 0.5,
        "cycles_per_mac_basis": ("CMSIS-NN q7 __SMLAD ~0.25 cyc/MAC for large "
                                 "blocked GEMM, derated 2x for 16x28 matrices"),
        "freq_hz": 80e6,
        "active_uA_per_MHz": 100.0,
        "current_basis": "STM32L4 datasheet Run mode, ~100 uA/MHz at 1.8 V",
        "vdd": 1.8,
    },
    "cortex_m55_helium": {
        "name": "Cortex-M55 + Helium @160 MHz (typical 22nm MCU, 0.9 V)",
        "cycles_per_mac": 0.25,
        "cycles_per_mac_basis": ("Helium MVE 8-bit ~0.125 cyc/MAC peak, "
                                 "derated 2x for small matrices"),
        "freq_hz": 160e6,
        "active_uA_per_MHz": 40.0,
        "current_basis": "vendor-typical 40 uA/MHz class for M55 at 0.9 V",
        "vdd": 0.9,
    },
}


def macs_per_step(cell):
    n = IN_FEATURES + H
    if cell == "lstm":
        return 4 * H * n            # i, f, g, o gates
    return 4 * H * n                # W1, W2, Wa, Wb


def macs_per_inference(cell):
    return macs_per_step(cell) * N_STEPS + H * K_OUT


def main():
    rows = list(csv.DictReader(open(os.path.join(REPORTS, "ppa.csv"))))
    out = {"assumptions": {
        "ops_per_mac": 2,
        "macs_per_step": macs_per_step("cfc"),
        "n_steps_per_inference": N_STEPS,
        "macs_per_inference_cfc": macs_per_inference("cfc"),
        "note": ("Gop/s counts 2 ops per MAC. The folded datapath issues one "
                 "MAC per cycle by design (no parallelism), so these numbers "
                 "are a property of the chosen microarchitecture, not of the "
                 "technology: SKY130 130nm vs Chipmunk's 65nm accounts for "
                 "perhaps 4-6x, the serial folding for the rest."),
        "reference_chipmunk_gops_per_mw": 3.08,
        "elision_note": ("Latency comes from measured cycles/step, not the "
                         "un-elided 1811 ceiling: M4 skips a tanh row's MAC "
                         "cycles when its gate is railed. `gops` counts all "
                         "algorithmic MACs over the measured time (the fair "
                         "basis against an MCU that must execute every one); "
                         "`gops_issued` counts only MACs actually issued. "
                         "Report whichever is used and say which."),
    }, "design_points": {}, "mcu_reference": {}}

    print(f"{'design point':14s} {'MACs/step':>10s} {'lat us':>8s} "
          f"{'mW':>7s} {'Gop/s':>8s} {'Gop/s/mW':>9s} {'pJ/MAC':>8s} "
          f"{'uJ/inf':>8s}")
    for r in rows:
        dp = r["design_point"]
        cell = r["cell"]
        m = macs_per_step(cell)
        lat_s = float(r["latency_us_per_step"]) * 1e-6
        p_w = float(r["power_total_w"])
        e_step_j = float(r["energy_nj_per_step"]) * 1e-9
        gops = 2 * m / lat_s / 1e9
        gops_per_mw = gops / (p_w * 1e3)
        pj_per_mac = e_step_j / m * 1e12
        e_inf_uj = (e_step_j * N_STEPS) * 1e6

        # M4 elision skips MAC cycles, and the datapath issues exactly one MAC
        # per cycle, so the cycles it saves are MACs never issued. Crediting a
        # shorter latency while still counting all `m` MACs would inflate the
        # rate. `gops` keeps its meaning — algorithmic work delivered per unit
        # time, the fair basis against an MCU that must execute every MAC —
        # while `gops_issued` is the raw hardware issue rate. They differ by
        # exactly the elided fraction.
        m_exec = m
        if r.get("cycles_per_step") and r.get("cycles_per_step_worstcase"):
            elided = (float(r["cycles_per_step_worstcase"])
                      - float(r["cycles_per_step"]))
            m_exec = m - elided
        gops_issued = 2 * m_exec / lat_s / 1e9

        out["design_points"][dp] = {
            "macs_per_step": m,
            "macs_executed_per_step": round(m_exec, 2),
            "macs_elided_frac": round((m - m_exec) / m, 5),
            "cycles_source": r.get("cycles_source", "unknown"),
            "latency_us_per_step": float(r["latency_us_per_step"]),
            "latency_us_per_step_worstcase": float(
                r.get("latency_us_per_step_worstcase") or 0) or None,
            "power_mw": p_w * 1e3,
            "gops": round(gops, 4),
            "gops_per_mw": round(gops_per_mw, 5),
            "gops_issued": round(gops_issued, 4),
            "gops_per_mw_issued": round(gops_issued / (p_w * 1e3), 5),
            "pj_per_mac": round(pj_per_mac, 2),
            "energy_uj_per_inference": round(e_inf_uj, 3),
            "vs_chipmunk_gops_per_mw": round(3.08 / gops_per_mw, 1),
        }
        print(f"{dp:14s} {m:10d} {float(r['latency_us_per_step']):8.2f} "
              f"{p_w*1e3:7.3f} {gops:8.4f} {gops_per_mw:9.4f} "
              f"{pj_per_mac:8.2f} {e_inf_uj:8.2f}")

    # ---- MCU reference for the same model ----
    macs = macs_per_inference("cfc")
    print(f"\nMCU reference for the same {macs} MACs/inference:")
    for key, m in MCU_REF.items():
        cycles = macs * m["cycles_per_mac"]
        t_s = cycles / m["freq_hz"]
        i_a = m["active_uA_per_MHz"] * 1e-6 * (m["freq_hz"] / 1e6)
        p_w = i_a * m["vdd"]
        e_j = p_w * t_s
        out["mcu_reference"][key] = {
            **{k: v for k, v in m.items()},
            "macs_per_inference": macs,
            "cycles_per_inference": int(cycles),
            "time_ms_per_inference": round(t_s * 1e3, 4),
            "active_power_mw": round(p_w * 1e3, 3),
            "energy_uj_per_inference": round(e_j * 1e6, 2),
        }
        print(f"  {m['name']:44s} {t_s*1e3:7.3f} ms  {p_w*1e3:7.2f} mW  "
              f"{e_j*1e6:8.2f} uJ/inference")

    # ---- accelerator-vs-MCU, raw AND technology-normalized ----
    # Dynamic energy per operation scales roughly as C*Vdd^2, with C ~ feature
    # size. Normalizing SKY130 130nm/1.8V to a target node/voltage:
    #   scale = (L_target/130nm) * (Vdd_target/1.8V)^2
    # This is a first-order estimate, stated as such — it is the standard way
    # cross-node efficiency numbers are compared, and hiding the raw number
    # would be worse than publishing both.
    NODE = {"cortex_m4_stm32l4": (90.0, 1.8),      # STM32L4 ~90nm class
            "cortex_m55_helium": (22.0, 0.9)}
    if "dp2_8b_lut" in out["design_points"]:
        acc_uj = out["design_points"]["dp2_8b_lut"]["energy_uj_per_inference"]
        cmp_out = {}
        print(f"\ndp2 = {acc_uj:.2f} uJ/inference (SKY130 130nm, 1.80 V):")
        for k, v in out["mcu_reference"].items():
            L, vdd = NODE[k]
            scale = (L / 130.0) * (vdd / 1.8) ** 2
            scaled = acc_uj * scale
            cmp_out[k] = {
                "mcu_uj": v["energy_uj_per_inference"],
                "accel_uj_raw_sky130": acc_uj,
                "tech_scale_to_mcu_node": round(scale, 4),
                "accel_uj_scaled_to_mcu_node": round(scaled, 3),
                "ratio_raw_mcu_over_accel":
                    round(v["energy_uj_per_inference"] / acc_uj, 2),
                "ratio_scaled_mcu_over_accel":
                    round(v["energy_uj_per_inference"] / scaled, 2),
                "node_nm": L, "vdd": vdd,
            }
            print(f"  vs {v['name'][:40]:42s} raw {cmp_out[k]['ratio_raw_mcu_over_accel']:5.2f}x"
                  f"   node-normalized {cmp_out[k]['ratio_scaled_mcu_over_accel']:5.2f}x"
                  f"  (accel -> {scaled:.3f} uJ at {L:.0f}nm/{vdd}V)")
        cmp_out["caveat"] = (
            "RAW ratios put the folded SKY130 130nm design at parity with a "
            "Cortex-M4 and BEHIND an M55+Helium. That is the honest number and "
            "must be reported. First-order C*Vdd^2 node normalization puts it "
            "ahead of both, and the folded single-MAC schedule (1 MAC/cycle, "
            "no parallelism, R5-14 unexplored) is a further self-imposed "
            "handicap. The defensible claim is therefore about energy per "
            "inference AT MATCHED TECHNOLOGY plus the duty-cycled idle-power "
            "advantage (R5-8), NOT an unqualified 'accelerators win'.")
        out["accelerator_vs_mcu_dp2"] = cmp_out

    with open(os.path.join(REPORTS, "efficiency.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(REPORTS, "efficiency.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design_point", "macs_per_step", "gops", "gops_per_mw",
                    "pj_per_mac", "energy_uj_per_inference"])
        for dp, v in out["design_points"].items():
            w.writerow([dp, v["macs_per_step"], v["gops"], v["gops_per_mw"],
                        v["pj_per_mac"], v["energy_uj_per_inference"]])
    print("\nWrote hardware/reports/efficiency.{json,csv}")


if __name__ == "__main__":
    main()
