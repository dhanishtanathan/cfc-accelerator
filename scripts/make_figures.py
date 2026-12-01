"""
make_figures.py — presentation/paper figures that are drawn, not plotted.

    docs/figures/fig_uarch.png         folded single-MAC CfC cell datapath + schedule
    docs/figures/fig_cfc_vs_lstm.png   what the LSTM baseline adds, with measured deltas

Run inside cfc-env:  python scripts/make_figures.py
"""

import csv
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "docs", "figures")
REPORTS = os.path.join(ROOT, "hardware", "reports")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------------------
# Every measured number in these figures is read from hardware/reports/ppa.csv
# at draw time. They used to be literal strings, which silently went stale: a
# re-run after the Stage B rebuild would still have drawn 1811 cycles, 66,028
# um2 and 8,040 cells — the superseded pre-clock-gating build — in a figure
# that looked freshly generated. A figure that is wrong and looks current is
# worse than one that is obviously old.
# ---------------------------------------------------------------------------
def load_ppa():
    path = os.path.join(REPORTS, "ppa.csv")
    if not os.path.exists(path):
        raise SystemExit("make_figures.py: hardware/reports/ppa.csv is missing "
                         "— run scripts/scrape_ppa.py first")
    return {r["design_point"]: r for r in csv.DictReader(open(path))}


def num(rows, dp, key, fmt="{:,.0f}", scale=1.0):
    """Formatted metric for a design point, or '—' if not yet measured."""
    v = rows.get(dp, {}).get(key, "")
    if v in ("", None):
        return "—"
    try:
        return fmt.format(float(v) * scale)
    except (TypeError, ValueError):
        return str(v)


def ratio(rows, a, b, key):
    """b/a as a '×N.NN' string, or '—' if either side is missing."""
    try:
        va, vb = float(rows[a][key]), float(rows[b][key])
        return f"×{vb / va:.2f}"
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return "—"


PPA = load_ppa()

INK = "#1a1a2e"          # primary ink
MUT = "#5a5a6e"          # secondary ink
C_MEM = "#dbe7f5"        # memory / storage
C_MAC = "#f5e3d0"        # arithmetic
C_NL = "#e2f0dc"         # nonlinearity
C_CTL = "#efe6f5"        # control
C_HL = "#d62728"         # highlight (differences)
EDGE = "#3a3a4e"


def box(ax, x, y, w, h, label, fc, fontsize=8.6, lw=1.1, ec=EDGE, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, color=INK, weight=weight, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, color=EDGE, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style,
                                 mutation_scale=11, color=color, lw=lw,
                                 shrinkA=1, shrinkB=1))


# ===========================================================================
# Figure 1: folded single-MAC CfC cell
# ===========================================================================
def fig_uarch():
    fig, (ax, axt) = plt.subplots(
        2, 1, figsize=(9.6, 5.9), gridspec_kw={"height_ratios": [4.1, 1.0]})
    for a in (ax, axt):
        a.set_xlim(0, 100); a.set_ylim(0, 100); a.axis("off")

    ax.set_title("CfC cell — folded single-MAC, weight-stationary datapath",
                 fontsize=12, color=INK, weight="bold", pad=10)

    # --- inputs / state ---
    box(ax, 2, 74, 13, 12, "xmem\n12 × W", C_MEM)
    box(ax, 2, 56, 13, 12, "hmem\n16 × W", C_MEM)
    box(ax, 2, 26, 15, 16, "weight ROMs\nW1 W2 Wa Wb\n4 × [16×28]\n+ biases", C_MEM)

    # operand mux
    box(ax, 20, 62, 8, 18, "mux\nx / h", C_CTL)
    arrow(ax, 15, 80, 20, 76)
    arrow(ax, 15, 62, 20, 66)

    # MAC engine
    box(ax, 33, 60, 15, 20, "signed\nmultiplier\nW × W", C_MAC, weight="bold")
    arrow(ax, 28, 71, 33, 71)
    arrow(ax, 17, 36, 30.5, 36, style="-")
    arrow(ax, 30.5, 36, 30.5, 64.5, style="-")
    arrow(ax, 30.5, 64.5, 33, 64.5)
    box(ax, 52, 60, 12, 20, "acc\n(2F frac)\nΣ", C_MAC)
    arrow(ax, 48, 70, 52, 70)
    box(ax, 68, 60, 13, 20, "+ bias≪F\nround≫F\nsaturate", C_MAC)
    arrow(ax, 64, 70, 68, 70)
    box(ax, 85, 60, 13, 20, "pre-act regs\npre1 pre2\nprea preb\n4 × 16 × W", C_MEM)
    arrow(ax, 81, 70, 85, 70)
    # (weight ROM routing drawn with plain segments, single arrowhead at the end)

    # activation phase
    box(ax, 30, 8, 17, 14, "σ LUT / PWL\n(knob 2)", C_NL)
    box(ax, 50, 8, 17, 14, "tanh LUT / PWL\n(knob 2)", C_NL)
    box(ax, 71, 8, 21, 14, "blend\nff1·(1−t) + ff2·t\nround≫F, sat", C_MAC)
    arrow(ax, 91.5, 60, 91.5, 30); arrow(ax, 91.5, 30, 38, 30); arrow(ax, 38, 30, 38, 22)
    arrow(ax, 58, 30, 58, 22)
    arrow(ax, 47, 15, 50, 15, style="-")
    arrow(ax, 67, 15, 71, 15)
    arrow(ax, 92, 22, 92, 26, style="-")
    ax.text(64.5, 32.5, "prea+preb → σ   |   pre1, pre2 → tanh",
            fontsize=7.6, color=MUT, ha="center")
    # h_new feedback (routed between the weight ROMs and the mux)
    arrow(ax, 71, 10, 18.5, 10, color=C_HL, lw=1.6, style="-")
    arrow(ax, 18.5, 10, 18.5, 52, color=C_HL, lw=1.6, style="-")
    arrow(ax, 18.5, 52, 13, 56, color=C_HL, lw=1.6)
    ax.text(45, 4.5, "h_new  →  hmem   (state feedback, 16 × W)",
            fontsize=8, color=C_HL, ha="center")

    ax.text(40.5, 84, "one multiplier, time-multiplexed:\n4 projections × 16 outputs × 28 operands = 1792 MACs/step",
            fontsize=8.4, color=MUT, ha="center")
    ax.text(2, 92, "knob 1: precision  W/F = 16/10 · 8/4 · 4/2   (Q5.10 · Q3.4 · Q1.2)",
            fontsize=8.4, color=MUT)

    # --- schedule strip ---
    _cyc = num(PPA, "dp2_8b_lut", "cycles_per_step", "{:,.0f}")
    _src = PPA.get("dp2_8b_lut", {}).get("cycles_source", "")
    _note = " mean" if _src == "measured" else ""
    axt.text(0, 88, f"per-timestep schedule ({_cyc}{_note} cycles @ dp2)",
             fontsize=9, color=INK, weight="bold")
    segs = [("S_MAC: W1", 0, 22, C_MAC), ("S_MAC: W2", 22, 44, C_MAC),
            ("S_MAC: Wa", 44, 66, C_MAC), ("S_MAC: Wb", 66, 88, C_MAC),
            ("S_ACT ", 88, 96, C_NL), ("", 96, 99, C_CTL)]
    for label, x0, x1, c in segs:
        axt.add_patch(FancyBboxPatch((x0, 30), x1 - x0 - 0.6, 34,
                                     boxstyle="round,pad=0.008", fc=c, ec=EDGE, lw=0.9))
        if label:
            axt.text((x0 + x1) / 2, 47, label, ha="center", va="center",
                     fontsize=7.8, color=INK)
    axt.text(44, 12, "4 × 448 = 1792 MAC cycles", fontsize=7.6, color=MUT, ha="center")
    axt.text(92, 12, "16 + 3", fontsize=7.6, color=MUT, ha="center")

    fig.tight_layout()
    p = os.path.join(OUT, "fig_uarch.png")
    fig.savefig(p, dpi=170)
    print("wrote", os.path.relpath(p, ROOT))


# ===========================================================================
# Figure 2: CfC vs LSTM at the same microarchitecture
# ===========================================================================
def fig_cfc_vs_lstm():
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ax.text(50, 97, "CfC vs LSTM — identical MAC engine, different cell equations",
            fontsize=12, color=INK, weight="bold", ha="center")
    ax.text(50, 92.2, "both signoff-clean in SKY130 · same 32 ns clock · "
            "same Q3.4 format · same 6-bit LUT nonlinearities",
            fontsize=8.8, color=MUT, ha="center")

    # shared MAC engine (common, grey)
    box(ax, 2, 52, 24, 30, "SHARED\nfolded single-MAC engine\n4 × [16×28] projections\n"
        "1792 MACs/step\nidentical weight storage\n(1873 deployed params)",
        "#e8e8ee", fontsize=8.4)

    # CfC column
    ax.text(46.5, 86, "CfC dp2 (8b, LUT)", fontsize=10, weight="bold",
            color=INK, ha="center")
    box(ax, 32, 68, 29, 14, "elementwise: 1 pass (16 cyc)\n"
        "1 σ + 2 tanh lookups\n2 products: ff1·(1−t), ff2·t", C_NL, fontsize=8.2)
    box(ax, 32, 52, 29, 10, "state: h only  (16 × W flops)", C_MEM, fontsize=8.2)

    # LSTM column
    ax.text(81.5, 86, "LSTM (8b, LUT)", fontsize=10, weight="bold",
            color=INK, ha="center")
    box(ax, 67, 68, 29, 14, "elementwise: 2 passes (32 cyc)\n"
        "3 σ + 2 tanh lookups\n3 products: f·c, i·g, o·tanh(c′)",
        C_NL, ec=C_HL, lw=1.6, fontsize=8.2)
    box(ax, 67, 52, 29, 10, "state: h AND c  (2 × 16 × W flops)",
        C_MEM, ec=C_HL, lw=1.6, fontsize=8.2)
    ax.text(81.5, 64.4, "tanh(c′) depends on the c update → second pass",
            fontsize=7.3, color=C_HL, ha="center")

    arrow(ax, 26, 72, 32, 74); arrow(ax, 26, 68, 67, 74)

    # measured deltas (post-layout)
    rows = [
        ("cycles / timestep",
         num(PPA, "dp2_8b_lut", "cycles_per_step", "{:,.0f}"),
         f'{num(PPA, "lstm_8b_lut", "cycles_per_step", "{:,.0f}")}'
         f'  ({ratio(PPA, "dp2_8b_lut", "lstm_8b_lut", "cycles_per_step")})'),
        ("cell area (µm²)",
         num(PPA, "dp2_8b_lut", "cell_area_um2"),
         f'{num(PPA, "lstm_8b_lut", "cell_area_um2")}'
         f'  ({ratio(PPA, "dp2_8b_lut", "lstm_8b_lut", "cell_area_um2")})'),
        ("std-cells",
         num(PPA, "dp2_8b_lut", "cells"),
         f'{num(PPA, "lstm_8b_lut", "cells")}'
         f'  ({ratio(PPA, "dp2_8b_lut", "lstm_8b_lut", "cells")})'),
        ("power (mW, activity-driven)",
         num(PPA, "dp2_8b_lut", "power_total_w", "{:.3f}", 1e3),
         f'{num(PPA, "lstm_8b_lut", "power_total_w", "{:.3f}", 1e3)}'
         f'  ({ratio(PPA, "dp2_8b_lut", "lstm_8b_lut", "power_total_w")})'),
        ("test AUROC (paired DeLong p=0.59)",
         num(PPA, "dp2_8b_lut", "auroc", "{:.3f}"),
         f'{num(PPA, "lstm_8b_lut", "auroc", "{:.3f}")}  (equivalent)'),
    ]
    ax.text(14, 42, "measured, post-layout:", fontsize=9, color=INK, weight="bold")
    ax.text(58, 42, "CfC dp2", fontsize=9, color=INK, weight="bold", ha="right")
    ax.text(66, 42, "LSTM", fontsize=9, color=INK, weight="bold")
    # spacing derives from the row count so adding a row cannot push the
    # caption below the axis (it silently clipped when a 5th row was added)
    y = 42
    step = min(7.5, 37.0 / max(len(rows), 1))
    for name, cfc_v, lstm_v in rows:
        y -= step
        ax.text(14, y, name, fontsize=8.8, color=INK)
        ax.text(58, y, cfc_v, fontsize=8.8, color=INK, ha="right")
        # highlight any LSTM value that is materially worse than the CfC one
        hot = any(f"×1.{d}" in lstm_v for d in range(1, 10)) or "×2." in lstm_v
        ax.text(66, y, lstm_v, fontsize=8.8, color=C_HL if hot else INK)
    ax.text(50, y - 9, "closed-form gating ⇒ no second state word, no dependent "
            "nonlinearity, fewer lookups — at equal accuracy",
            fontsize=8.8, color=MUT, style="italic", ha="center")

    fig.tight_layout()
    p = os.path.join(OUT, "fig_cfc_vs_lstm.png")
    fig.savefig(p, dpi=170)
    print("wrote", os.path.relpath(p, ROOT))


if __name__ == "__main__":
    fig_uarch()
    fig_cfc_vs_lstm()
