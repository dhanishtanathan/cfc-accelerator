#!/usr/bin/env python3
"""Generate the three IEEE Access paper figures from measured results.

  fig_uarch.pdf     -- microarchitecture block diagram (drawn, no data)
  fig_breakdown.pdf -- per-block logic-area stacked bars (breakdown.json,
                       regenerated from the CURRENT gated signoff netlists)
  fig_pareto.pdf    -- PhysioNet AUROC vs energy/step (ppa.csv)

Output: ~/paper_figs/{pdf,png}. PNG twins are for visual verification only.
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPORTS = os.path.join(ROOT, "hardware", "reports")
OUT = os.path.expanduser("~/paper_figs")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
})

# paper-facing configuration names, keyed by repo design-point ids
NAME = {
    "dp1_16b_lut": "C16-LUT", "dp6_16b_pwl": "C16-PWL",
    "dp2_8b_lut": "C8-LUT", "dp3_8b_pwl": "C8-PWL",
    "dp5_4b_lut": "C4-LUT", "dp4_4b_pwl": "C4-PWL",
    "lstm_8b_lut": "LSTM", "dp2_8b_lut_ungated": "C8-LUT\nungated",
}


def save(fig, stem):
    fig.savefig(os.path.join(OUT, stem + ".pdf"))
    fig.savefig(os.path.join(OUT, stem + ".png"), dpi=300)
    plt.close(fig)
    print("wrote", stem)


# ============================================================ fig_pareto ====
def fig_pareto():
    rows = {}
    with open(os.path.join(REPORTS, "ppa.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["design_point"]] = r

    cfc = ["dp1_16b_lut", "dp6_16b_pwl", "dp2_8b_lut", "dp3_8b_pwl",
           "dp5_4b_lut", "dp4_4b_pwl"]
    pts = {}
    for dp in cfc + ["lstm_8b_lut"]:
        pts[dp] = (float(rows[dp]["energy_nj_per_step"]),
                   float(rows[dp]["auroc"]))

    # non-dominated set among the six CfC configurations (higher AUROC,
    # lower energy); the LSTM is a control and stays off the frontier line
    front = []
    for dp in cfc:
        e, a = pts[dp]
        if not any(pts[o][0] <= e and pts[o][1] >= a and pts[o] != pts[dp]
                   for o in cfc):
            front.append(dp)
    front.sort(key=lambda d: pts[d][0])
    print("frontier:", front)

    PREC_COLOR = {16: "#0072B2", 8: "#D55E00", 4: "#009E73"}
    fig, ax = plt.subplots(figsize=(3.5, 2.7))

    # frontier staircase behind the points
    fx = [pts[d][0] for d in front]
    fy = [pts[d][1] for d in front]
    ax.step(fx, fy, where="post", color="#888888", lw=0.9, ls="--",
            zorder=1, label="Pareto frontier")

    # float32 software reference
    ax.axhline(0.7906, color="#444444", lw=0.7, ls=":", zorder=1)
    ax.text(168, 0.7906 + 0.0008, "float32 software (0.7906)",
            fontsize=6.0, color="#444444", ha="right", va="bottom")

    offs = {  # label offsets (pt) per point, tuned to avoid collisions
        "dp1_16b_lut": (-6, -2, "right"), "dp6_16b_pwl": (-6, -2, "right"),
        "dp2_8b_lut": (5, 4, "left"), "dp3_8b_pwl": (6, -8, "left"),
        "dp5_4b_lut": (5, -9, "left"), "dp4_4b_pwl": (5, 4, "left"),
        "lstm_8b_lut": (-6, -2, "right"),
    }
    for dp in cfc:
        e, a = pts[dp]
        W = int(rows[dp]["W"])
        m = "o" if rows[dp]["nonlin"] == "lut" else "s"
        ax.scatter(e, a, s=26, marker=m, color=PREC_COLOR[W],
                   edgecolors="white", linewidths=0.6, zorder=3)
        dx, dy, ha = offs[dp]
        ax.annotate(NAME[dp], (e, a), textcoords="offset points",
                    xytext=(dx, dy), fontsize=6.2, ha=ha, zorder=4)
    e, a = pts["lstm_8b_lut"]
    ax.scatter(e, a, s=26, marker="D", color="#666666",
               edgecolors="white", linewidths=0.6, zorder=3)
    dx, dy, ha = offs["lstm_8b_lut"]
    ax.annotate("LSTM control", (e, a), textcoords="offset points",
                xytext=(dx, dy), fontsize=6.2, ha=ha, color="#444444",
                zorder=4)

    # legend: marker shape = nonlinearity, color = precision
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="", color="#0072B2", ms=4.5,
               label="16-bit"),
        Line2D([], [], marker="o", ls="", color="#D55E00", ms=4.5,
               label="8-bit"),
        Line2D([], [], marker="o", ls="", color="#009E73", ms=4.5,
               label="4-bit"),
        Line2D([], [], marker="o", ls="", color="#999999", ms=4.5,
               label="LUT", markerfacecolor="#999999"),
        Line2D([], [], marker="s", ls="", color="#999999", ms=4.5,
               label="PWL"),
        Line2D([], [], color="#888888", lw=0.9, ls="--",
               label="Pareto frontier"),
    ]
    ax.legend(handles=handles, fontsize=5.8, loc="lower right",
              frameon=False, ncol=2, columnspacing=1.0,
              handletextpad=0.4, borderaxespad=0.2)

    ax.set_xlabel("Energy per time step (nJ)", fontsize=7.5)
    ax.set_ylabel("PhysioNet-2012 AUROC (frozen seed, PTQ)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.set_xlim(30, 172)
    ax.set_ylim(0.752, 0.796)
    ax.grid(True, which="both", lw=0.3, color="#dddddd", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_pareto")


# ========================================================= fig_breakdown ====
def fig_breakdown():
    with open(os.path.join(REPORTS, "breakdown.json")) as f:
        bd = json.load(f)

    order = ["dp1_16b_lut", "dp6_16b_pwl", "dp2_8b_lut", "dp3_8b_pwl",
             "dp5_4b_lut", "dp4_4b_pwl", "lstm_8b_lut",
             "dp2_8b_lut_ungated"]
    order = [d for d in order if d in bd]

    # consolidated categories, stack bottom -> top; Okabe-Ito CVD-safe hues
    CATS = [
        ("Weight/bias ROM + addressing", "#0072B2",
         ["weight/bias ROM + addressing"]),
        ("MAC datapath + accumulator", "#56B4E9",
         ["MAC datapath", "accumulator"]),
        ("Activation + blend", "#009E73", ["activation + blend"]),
        ("Pre-activation registers", "#E69F00", ["pre-activation regs"]),
        ("State registers (x, h, c)", "#F0E442",
         ["state regs (x)", "state regs (h)", "state regs (c)"]),
        ("Output registers", "#D55E00", ["output regs"]),
        ("Clock network (incl. ICG)", "#CC79A7", ["clock tree"]),
        ("Control FSM", "#4D4D4D", ["control FSM"]),
        ("Other", "#BBBBBB", None),  # everything not claimed above
    ]
    claimed = {b for _, _, bs in CATS if bs for b in bs}

    vals = {label: [] for label, _, _ in CATS}
    for dp in order:
        blocks = bd[dp]["blocks"]
        for label, _, bs in CATS:
            if bs is None:
                v = sum(x["area_um2"] for b, x in blocks.items()
                        if b not in claimed and "physical" not in b)
            else:
                v = sum(blocks.get(b, {}).get("area_um2", 0.0) for b in bs)
            vals[label].append(v / 1000.0)  # kum2

    xs = list(range(len(order)))
    # visual gap before the two controls
    xpos = [i + (0.55 if i >= len(order) - 2 else 0.0) for i in xs]

    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    bottom = [0.0] * len(order)
    for label, color, _ in CATS:
        v = vals[label]
        ax.bar(xpos, v, width=0.7, bottom=bottom, color=color,
               edgecolor="white", linewidth=0.4, label=label, zorder=3)
        bottom = [a + b for a, b in zip(bottom, v)]

    for x, t in zip(xpos, bottom):
        ax.text(x, t + 1.5, f"{t:.1f}", ha="center", va="bottom",
                fontsize=5.8, color="#333333")

    SHORT = {"dp1_16b_lut": "C16\nLUT", "dp6_16b_pwl": "C16\nPWL",
             "dp2_8b_lut": "C8\nLUT", "dp3_8b_pwl": "C8\nPWL",
             "dp5_4b_lut": "C4\nLUT", "dp4_4b_pwl": "C4\nPWL",
             "lstm_8b_lut": "LSTM", "dp2_8b_lut_ungated": "C8-LUT\nungated"}
    ax.set_xticks(xpos)
    ax.set_xticklabels([SHORT[d] for d in order], fontsize=6.2)
    ax.set_ylabel("Logic cell area (10³ µm²)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.set_ylim(0, 132)
    ax.grid(True, axis="y", lw=0.3, color="#dddddd", zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=5.4, loc="upper right",
              frameon=False, borderaxespad=0.1, handlelength=1.0,
              handleheight=1.0, labelspacing=0.35)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_breakdown")


# ============================================================= fig_uarch ====
# Microarchitecture block diagram.  Drawn on an explicit Manhattan grid: every
# block exposes named edge anchors, every wire is an orthogonal polyline with
# rounded corners, and every arrowhead is the same polygon.  No diagonals, and
# no arrow that stops short of (or overruns) a block edge.  Reads no data.
import numpy as np
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Polygon, Circle

C_STORE = "#eef1f4"   # storage: ROM, register files, banks
C_COMP = "#dbe9f6"    # compute: MAC, activations, blend, dt scaler
C_CTRL = "#fdf3dc"    # control: FSM
EDGE = "#3a3f45"      # block outline
WIRE = "#26292c"      # datapath wire
CWIRE = "#a5322f"     # control wire (gate-rail elision)

HEAD_L = 2.2          # arrowhead length, canvas units
HEAD_W = 1.6          # arrowhead width
CORNER = 1.8          # wire corner radius

_FIT = []             # (text artist, containing box) -- checked by fit_texts()


class Blk:
    """Axis-aligned block with named edge anchors (t/b take x, l/r take y)."""

    def __init__(self, ax, x0, y0, x1, y1, text="", fc=C_COMP, fs=5.6,
                 lw=0.7, round_size=1.1, fit=True):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        ax.add_patch(FancyBboxPatch(
            (x0, y0), x1 - x0, y1 - y0,
            boxstyle="round,pad=0,rounding_size=%.2f" % round_size,
            fc=fc, ec=EDGE, lw=lw, mutation_aspect=1.0, zorder=2))
        if text:
            a = ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center",
                        va="center", fontsize=fs, zorder=3, color="#111111",
                        linespacing=1.4)
            if fit:
                _FIT.append((a, (x0, y0, x1, y1)))

    def t(self, x=None):
        return ((self.x0 + self.x1) / 2 if x is None else x, self.y1)

    def b(self, x=None):
        return ((self.x0 + self.x1) / 2 if x is None else x, self.y0)

    def l(self, y=None):
        return (self.x0, (self.y0 + self.y1) / 2 if y is None else y)

    def r(self, y=None):
        return (self.x1, (self.y0 + self.y1) / 2 if y is None else y)


def fit_texts(ax, pad_x=2.2, pad_y=1.6):
    """Shrink any block label that would spill outside its own block."""
    fig = ax.figure
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    for a, (x0, y0, x1, y1) in _FIT:
        for _ in range(40):
            bb = a.get_window_extent(renderer=rend)
            (dx0, dy0), (dx1, dy1) = inv.transform([(bb.x0, bb.y0),
                                                    (bb.x1, bb.y1)])
            if (dx1 - dx0 <= x1 - x0 - pad_x) and (dy1 - dy0 <= y1 - y0 - pad_y):
                break
            a.set_fontsize(a.get_fontsize() * 0.96)
        else:
            print("  ! label still tight:", a.get_text()[:28])


def _rounded(pts, r):
    """Polyline through pts; every interior corner arced by radius r."""
    verts, codes = [pts[0]], [Path.MOVETO]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        d0, d1 = p0 - p1, p2 - p1
        l0, l1 = float(np.hypot(*d0)), float(np.hypot(*d1))
        rr = min(r, l0 / 2.0, l1 / 2.0)
        verts += [p1 + d0 / l0 * rr, p1, p1 + d1 / l1 * rr]
        codes += [Path.LINETO, Path.CURVE3, Path.CURVE3]
    verts.append(pts[-1])
    codes.append(Path.LINETO)
    return Path([tuple(v) for v in verts], codes)


def wire(ax, *pts, **kw):
    """Orthogonal wire through pts; arrowhead on the last point by default."""
    head = kw.pop("head", True)
    color = kw.pop("color", WIRE)
    lw = kw.pop("lw", 0.85)
    ls = kw.pop("ls", "-")
    z = kw.pop("z", 1)
    r = kw.pop("r", CORNER)
    pts = [np.asarray(p, dtype=float) for p in pts]
    if head:
        d = pts[-1] - pts[-2]
        u = d / float(np.hypot(*d))
        n = np.array([-u[1], u[0]])
        tip = pts[-1].copy()
        base = tip - u * HEAD_L
        ax.add_patch(Polygon([tip, base + n * HEAD_W / 2,
                              base - n * HEAD_W / 2],
                             closed=True, fc=color, ec=color, lw=0.2,
                             joinstyle="miter", zorder=z + 1))
        pts[-1] = tip - u * (HEAD_L * 0.9)   # line stops inside the head
    ax.add_patch(PathPatch(_rounded(pts, r), fc="none", ec=color, lw=lw,
                           ls=ls, capstyle="butt", joinstyle="round",
                           zorder=z))


def junction(ax, p, color=WIRE, rr=0.7, z=4):
    ax.add_patch(Circle(p, rr, fc=color, ec="none", zorder=z))


def fig_uarch():
    del _FIT[:]
    X0, X1, Y0, Y1 = -1.0, 117.0, -1.0, 101.0
    W_IN = 3.5                                   # IEEE single-column width
    fig = plt.figure(figsize=(W_IN, W_IN * (Y1 - Y0) / (X1 - X0)))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- storage column -----------------------------------------------------
    rom = Blk(ax, 3, 78, 27, 93,
              "Weight / bias ROM\n$W_a\\ \\ W_b\\ \\ W_1\\ \\ W_2$",
              C_STORE, fs=5.6)
    xreg = Blk(ax, 3, 62, 27, 73, "Input regs\n$x$   (12$\\times$$W$)",
               C_STORE, fs=5.6)
    hreg = Blk(ax, 3, 45, 27, 56, "State regs\n$h$   (16$\\times$$W$)",
               C_STORE, fs=5.6)

    # ---- folded MAC datapath ------------------------------------------------
    mux = Blk(ax, 30.5, 44, 35, 71, "", "#ffffff", round_size=0.8)
    ax.text(32.75, 57.5, "m u x", ha="center", va="center", fontsize=4.6,
            rotation=90, zorder=3)
    mult = Blk(ax, 40, 62, 50, 72, "$\\times$", C_COMP, fs=9, fit=False)
    acc = Blk(ax, 39, 49, 54, 58, "acc  $\\Sigma$\n(2$F$ frac)", C_COMP, fs=5.5)
    rnd = Blk(ax, 34, 37.5, 56, 46.5, "round $\\ggg F$,\nsaturate", C_COMP,
              fs=5.5)

    # ---- pre-activation banks -----------------------------------------------
    Blk(ax, 58, 35.5, 72, 80, "", C_STORE, round_size=1.4)
    ax.text(60.0, 84.0, "pre-activation banks", ha="center",
            va="center", fontsize=4.9)
    BUS_X, TAP_X = 60.5, 63.0
    banks = [("$t_a$", 74.0), ("$t_b$", 63.5),
             ("$\\tilde f_1$", 53.0), ("$\\tilde f_2$", 42.5)]
    for label, yc in banks:
        Blk(ax, TAP_X, yc - 3.4, 70, yc + 3.4, label, "#ffffff", fs=6.0,
            lw=0.6, round_size=0.8, fit=False)

    # ---- nonlinearity / blend column ----------------------------------------
    scal = Blk(ax, 76.5, 78, 104.5, 92,
               "log-domain $\\Delta t$ scaler\n2 shift-adds, no multiplier",
               C_COMP, fs=5.4)
    sig = Blk(ax, 76.5, 60, 104.5, 70, "$\\sigma$  (LUT / PWL)  $\\to t_i$",
              C_COMP, fs=5.5)
    tnh = Blk(ax, 76.5, 44, 104.5, 55, "tanh (LUT / PWL)\n$\\to f_1,\\ f_2$",
              C_COMP, fs=5.5)
    bln = Blk(ax, 76.5, 26, 104.5, 38,
              "blend  (single mult.)\n$(f_1{\\ll}F)+t_i(f_2{-}f_1)$",
              C_COMP, fs=5.4)

    # ---- control ------------------------------------------------------------
    fsm = Blk(ax, 3, 3, 72, 19, "", C_CTRL, round_size=1.4)
    ax.text(37.5, 13.2,
            "Control FSM:  schedule $W_a\\!\\to\\!W_b\\!\\to\\!W_1\\!\\to\\!W_2$"
            "  (gates first)\n$\\leq$ 1,811 cycles/step",
            ha="center", va="center", fontsize=5.5, linespacing=1.45, zorder=3)
    ax.text(37.5, 6.4,
            "$t_i$ railed (0 / $2^F$):  skip dead $W_1$/$W_2$ row"
            "  ($-$28 cycles)",
            ha="center", va="center", fontsize=5.2, color=CWIRE, zorder=3)

    # ---- top port: ts_code --------------------------------------------------
    ax.text(2, 96.6, "$ts\\_code$[4:0]   ($\\Delta t$)", fontsize=5.4,
            ha="left", va="center")
    wire(ax, (28.5, 96.6), (90.5, 96.6), scal.t(90.5))

    # ---- operand fetch ------------------------------------------------------
    wire(ax, rom.r(85), (45, 85), mult.t(45))          # weights -> multiplier
    wire(ax, xreg.r(67.5), mux.l(67.5))                # x -> mux
    wire(ax, hreg.r(50.5), mux.l(50.5))                # h -> mux
    wire(ax, mux.r(61), (37.5, 61), (37.5, 67), mult.l(67))

    # ---- MAC chain ----------------------------------------------------------
    wire(ax, mult.b(45), acc.t(45))
    wire(ax, acc.b(45), rnd.t(45))

    # ---- requantised result -> pre-activation banks -------------------------
    wire(ax, rnd.r(42.5), (BUS_X, 42.5), head=False, z=3)
    wire(ax, (BUS_X, 42.5), (BUS_X, 74.0), head=False, r=0, z=3)
    for _, yc in banks:
        wire(ax, (BUS_X, yc), (TAP_X, yc), lw=0.75, z=3)
        junction(ax, (BUS_X, yc), rr=0.62)

    # ---- banks -> nonlinearity column ---------------------------------------
    wire(ax, (70, 74.0), (74.25, 74.0), (74.25, 86), scal.l(86))    # t_a
    wire(ax, (70, 63.5), sig.l(63.5))                               # t_b
    wire(ax, (70, 53.0), tnh.l(53.0))                               # f1~
    wire(ax, (70, 42.5), (74.25, 42.5), (74.25, 48), tnh.l(48))     # f2~

    wire(ax, scal.b(90.5), sig.t(90.5))            # ta.dt -> sigmoid
    wire(ax, tnh.b(90.5), bln.t(90.5))             # f1, f2 -> blend

    # ---- t_i -> blend, down the right-hand lane -----------------------------
    wire(ax, sig.r(64), (108, 64), (108, 32), bln.r(32))
    ax.text(109.3, 48, "$t_i$", fontsize=5.4, ha="left", va="center")

    # ---- h_t feedback + h_out port ------------------------------------------
    wire(ax, bln.b(90.5), (90.5, 21), (11, 21), hreg.b(11))
    junction(ax, (90.5, 21))
    wire(ax, (90.5, 21), (105.5, 21))
    ax.text(50, 22.4, "$h_t$", fontsize=5.6, ha="center", va="bottom")
    ax.text(98, 22.4, "$h\\_out$", fontsize=5.4, ha="center", va="bottom")

    # ---- gate-rail elision (control path, dashed) ---------------------------
    wire(ax, sig.r(67.5), (112, 67.5), (112, 6.4), fsm.r(6.4),
         color=CWIRE, lw=0.8, ls=(0, (2.6, 1.7)))

    fit_texts(ax)
    save(fig, "fig_uarch")


if __name__ == "__main__":
    fig_pareto()
    fig_breakdown()
    fig_uarch()
