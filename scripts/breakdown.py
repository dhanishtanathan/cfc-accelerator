#!/usr/bin/env python3
"""
breakdown.py — R5-6: per-block area breakdown from the signoff netlist.

Method
------
The design is a single flat module, so hierarchy-based reporting is impossible.
Instead this script parses the final (pre-power) gate-level netlist
(hardware/runs/<dp>/ppa/final/nl/*.nl.v), where Yosys/OpenROAD preserve the RTL
names of every register output net (\\u_cell.hmem[i][b], \\u_cell.acc[k], ...)
while anonymizing combinational nets. Cells are then attributed to functional
blocks structurally:

  * sequential cells  -> block of their named Q net (anonymous-Q clones are
    attributed by the registers their fanout reaches);
  * clock tree        -> cells driving clknet*/clk nets;
  * combinational     -> by (backward fan-in support, forward fan-out endpoints):
      - support only FSM counters + feeds MAC/pre-activation regs
                          => weight/bias ROM + read mux + addressing
        (the ROM read path is the ONLY datapath logic with no data fan-in)
      - support touches x/h/acc data + feeds acc/pre regs   => MAC datapath
      - support touches pre regs + feeds hmem/h_out         => activation + blend
      - feeds only FSM/done                                 => control
      - x_in/h_in port load path into xmem/hmem             => operand load mux
  * physical (decap/fill/tap/diode) -> excluded from logic area, reported.

Area comes from the merged nom_tt liberty of the run. Output:
  hardware/reports/breakdown.json / breakdown.csv / breakdown.png
"""
import json
import os
import re
import sys
import csv
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "hardware", "runs")
REPORTS = os.path.join(ROOT, "hardware", "reports")

DPS = ["dp1_16b_lut", "dp2_8b_lut", "dp3_8b_pwl", "dp4_4b_pwl", "lstm_8b_lut"]

OUT_PINS = {"X", "Y", "Q", "Q_N", "HI", "LO", "GCLK", "COUT", "SUM"}
PHYS = ("decap", "fill", "tapvpwrvgnd", "diode")

# register-array name -> functional block (CfC + LSTM cells)
SEQ_ROLE = {
    "hmem": "state regs (h)", "xmem": "state regs (x)",
    "cmem": "state regs (c)",
    "pre1": "pre-activation regs", "pre2": "pre-activation regs",
    "prea": "pre-activation regs", "preb": "pre-activation regs",
    "prei": "pre-activation regs", "pref": "pre-activation regs",
    "prego": "pre-activation regs", "preg": "pre-activation regs",
    "preo": "pre-activation regs",
    "acc": "accumulator", "h_out": "output regs", "done": "control FSM",
    "state": "control FSM", "proj": "control FSM", "oidx": "control FSM",
    "iidx": "control FSM", "aidx": "control FSM", "hidx": "control FSM",
}
FSM_GROUPS = {"state", "proj", "oidx", "iidx", "aidx", "done", "hidx"}
ADDR_GROUPS = {"proj", "oidx", "iidx", "aidx", "hidx"}
PRE_GROUPS = {"pre1", "pre2", "prea", "preb", "prei", "pref", "prego",
              "preg", "preo"}
DATA_GROUPS = {"hmem", "xmem", "cmem", "acc"}


_PDK_LIB = None


def pdk_lib():
    """Standard-cell liberty (per-cell areas) from the volare sky130A PDK."""
    global _PDK_LIB
    if _PDK_LIB is None:
        import glob
        hits = glob.glob(os.path.expanduser(
            "~/.volare/**/sky130A/libs.ref/sky130_fd_sc_hd/lib/"
            "sky130_fd_sc_hd__tt_025C_1v80.lib"), recursive=True)
        if not hits:
            sys.exit("PDK liberty not found under ~/.volare")
        _PDK_LIB = hits[0]
    return _PDK_LIB


def parse_liberty_areas(lib_path):
    areas = {}
    pat = re.compile(r'cell\s*\(\s*"?([\w]+)"?\s*\)')
    apat = re.compile(r"area\s*:\s*([\d.]+)")
    cur = None
    with open(lib_path, errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if m:
                cur = m.group(1)
                continue
            if cur is not None:
                a = apat.search(line)
                if a:
                    areas[cur] = float(a.group(1))
                    cur = None
    return areas


def parse_netlist(path):
    txt = open(path).read()
    inst_re = re.compile(r"(sky130_fd_sc_hd__\w+)\s+(\S+)\s+\(([^;]*)\);", re.S)
    pin_re = re.compile(r"\.(\w+)\(\s*(.*?)\s*\)\s*[,)]?", re.S)
    cells = []
    for m in inst_re.finditer(txt):
        ctype, cname, body = m.group(1), m.group(2), m.group(3)
        pins = {}
        for pm in pin_re.finditer(body):
            pins[pm.group(1)] = pm.group(2).strip()
        cells.append({"type": ctype, "name": cname, "pins": pins})
    return cells


def seq_group(qnet):
    m = re.match(r"\\?u_cell\.([A-Za-z_][A-Za-z0-9_]*)", qnet.lstrip("\\"))
    if m:
        return m.group(1)
    m = re.match(r"(h_out|done)", qnet.lstrip("\\"))
    if m:
        return m.group(1)
    return None


def build(cells):
    driver = {}       # net -> cell index
    loads = defaultdict(list)  # net -> [(cell index, pin)]
    for i, c in enumerate(cells):
        for pin, net in c["pins"].items():
            if not net:
                continue
            if pin in OUT_PINS:
                driver[net] = i
            else:
                loads[net].append((i, pin))
    return driver, loads


def analyze(dp):
    run = os.path.join(RUNS, dp, "ppa", "final")
    nl = None
    nld = os.path.join(run, "nl")
    for f in os.listdir(nld):
        if f.endswith(".nl.v"):
            nl = os.path.join(nld, f)
    areas = parse_liberty_areas(pdk_lib())
    cells = parse_netlist(nl)
    driver, loads = build(cells)

    is_seq = [bool(re.match(r"sky130_fd_sc_hd__(df|dl[rx]|edf|sdf)", c["type"]))
              for c in cells]
    is_phys = [any(p in c["type"] for p in PHYS) for c in cells]
    is_const = [c["type"].startswith("sky130_fd_sc_hd__conb") for c in cells]

    # --- clock tree: cells whose output net is a clk net, transitively -------
    clknets = {n for n in driver if re.match(r"clknet|clk$|\\?clk\b", n)}
    clock_cells = set()
    changed = True
    while changed:
        changed = False
        for i, c in enumerate(cells):
            if i in clock_cells or is_seq[i] or is_phys[i]:
                continue
            for pin, net in c["pins"].items():
                if pin in OUT_PINS and net in clknets:
                    clock_cells.add(i)
                    for p2, n2 in c["pins"].items():
                        if p2 not in OUT_PINS:
                            clknets.add(n2)
                    changed = True

    # --- sequential groups ---------------------------------------------------
    seq_g = {}
    for i, c in enumerate(cells):
        if not is_seq[i]:
            continue
        q = c["pins"].get("Q") or c["pins"].get("Q_N") or ""
        g = seq_group(q)
        seq_g[i] = g   # may be None (clone) -> resolved after fwd pass

    # --- backward support (iterative, memoized on nets) ----------------------
    sup_memo = {}

    def support(net):
        stack = [(net, False)]
        while stack:
            n, expanded = stack.pop()
            if n in sup_memo:
                continue
            d = driver.get(n)
            if d is None:                                   # primary input
                base = re.sub(r"\[\d+\]$", "", n.lstrip("\\"))
                sup_memo[n] = frozenset([f"port:{base}"]) \
                    if base in ("x_in", "h_in", "start", "rst_n") else frozenset()
                continue
            if is_seq[d]:
                g = seq_g.get(d)
                sup_memo[n] = frozenset([g]) if g else frozenset(["cloneQ"])
                continue
            if is_const[d] or is_phys[d]:
                sup_memo[n] = frozenset()
                continue
            ins = [x for p, x in cells[d]["pins"].items()
                   if p not in OUT_PINS and x]
            if not expanded:
                stack.append((n, True))
                stack.extend((x, False) for x in ins if x not in sup_memo)
            else:
                sup_memo[n] = frozenset().union(
                    *[sup_memo.get(x, frozenset()) for x in ins]) if ins \
                    else frozenset()
        return sup_memo[net]

    # --- forward endpoints ---------------------------------------------------
    fwd_memo = {}

    def endpoints(net):
        stack = [(net, False)]
        while stack:
            n, expanded = stack.pop()
            if n in fwd_memo:
                continue
            child_nets = []
            outs = set()
            base = re.sub(r"\[\d+\]$", "", n.lstrip("\\"))
            if base in ("h_out", "done"):
                outs.add(f"out:{base}")
            for (ci, pin) in loads.get(n, []):
                if is_seq[ci]:
                    g = seq_g.get(ci)
                    outs.add(g if g else "cloneQ")
                elif is_phys[ci] or ci in clock_cells:
                    continue
                else:
                    for p, x in cells[ci]["pins"].items():
                        if p in OUT_PINS and x:
                            child_nets.append(x)
            if not expanded:
                stack.append((n, True))
                stack.extend((x, False) for x in child_nets
                             if x not in fwd_memo)
            else:
                for x in child_nets:
                    outs |= fwd_memo.get(x, frozenset())
                fwd_memo[n] = frozenset(outs)
        return fwd_memo[net]

    # top-level output nets: mark ports (nets named h_out[..]/done with no loads)
    # handled inside endpoints() via base name.

    # --- classify ------------------------------------------------------------
    block_area = defaultdict(float)
    block_cells = defaultdict(int)
    unresolved = []

    def blk_of_seq(g):
        return SEQ_ROLE.get(g, f"other seq ({g})")

    # resolve anonymous-Q FF clones: first by shared D net (resizer clones
    # duplicate the FF on the same D cone), then by forward endpoints
    dnet_group = {}
    for i, c in enumerate(cells):
        if is_seq[i] and seq_g.get(i):
            d = c["pins"].get("D")
            if d:
                dnet_group[d] = seq_g[i]
    for i, c in enumerate(cells):
        if is_seq[i] and seq_g[i] is None:
            d = c["pins"].get("D")
            if d and d in dnet_group:
                seq_g[i] = dnet_group[d]
                continue
            q = c["pins"].get("Q") or c["pins"].get("Q_N")
            eps = endpoints(q) if q else frozenset()
            named = [e for e in eps if e and not str(e).startswith(("out:",))
                     and e != "cloneQ"]
            outs = [e[4:] for e in eps if str(e).startswith("out:")]
            seq_g[i] = named[0] if named else (outs[0] if outs else "state")

    for i, c in enumerate(cells):
        a = areas.get(c["type"], 0.0)
        if is_phys[i]:
            block_area["physical (decap/fill/tap/diode)"] += a
            block_cells["physical (decap/fill/tap/diode)"] += 1
            continue
        if i in clock_cells:
            block_area["clock tree"] += a
            block_cells["clock tree"] += 1
            continue
        if is_seq[i]:
            b = blk_of_seq(seq_g[i])
            block_area[b] += a
            block_cells[b] += 1
            continue
        if is_const[i]:
            block_area["const ties"] += a
            block_cells["const ties"] += 1
            continue
        ins = [x for p, x in c["pins"].items() if p not in OUT_PINS and x]
        out = next((x for p, x in c["pins"].items() if p in OUT_PINS and x),
                   None)
        sup = frozenset().union(*[support(x) for x in ins]) if ins \
            else frozenset()
        fwd = endpoints(out) if out else frozenset()
        supg = {s for s in sup if s and not str(s).startswith("port:")}
        fwdg = {f for f in fwd if f and not str(f).startswith("out:")}
        sup_ports = {s for s in sup if str(s).startswith("port:")}
        fwd_outs = {f for f in fwd if str(f).startswith("out:")}

        feeds_mac = bool(fwdg & ({"acc"} | PRE_GROUPS))
        feeds_state = bool(fwdg & DATA_GROUPS - {"acc"}) or bool(
            fwd_outs & {"out:h_out"})
        data_sup = bool(supg & DATA_GROUPS) or bool(
            sup_ports & {"port:x_in", "port:h_in"})
        pre_sup = bool(supg & PRE_GROUPS)

        if supg <= ADDR_GROUPS and not sup_ports and feeds_mac:
            b = "weight/bias ROM + addressing"
        elif supg <= FSM_GROUPS and sup_ports <= {"port:start", "port:rst_n"}:
            b = "control FSM"
        elif data_sup and feeds_mac:
            b = "MAC datapath"
        elif fwdg and fwdg <= PRE_GROUPS:
            b = "pre-activation regs"        # register hold/recirculation mux
        elif fwdg and fwdg <= {"hmem"} and not pre_sup:
            b = "state regs (h)"             # register hold/recirculation mux
        elif fwdg and fwdg <= {"xmem"}:
            b = "state regs (x)"             # register hold/recirculation mux
        elif pre_sup and (feeds_state or fwd_outs):
            b = "activation + blend"
        elif fwdg <= FSM_GROUPS and fwdg:
            b = "control FSM"
        elif sup_ports and feeds_state:
            b = "operand load mux"
        elif fwd_outs and not fwdg:
            b = "output regs"
        else:
            b = "unclassified"
            unresolved.append((c["type"], sorted(map(str, sup))[:6],
                               sorted(map(str, fwd))[:6]))
        block_area[b] += a
        block_cells[b] += 1

    total = sum(v for k, v in block_area.items()
                if "physical" not in k)
    return {
        "design_point": dp,
        "netlist": os.path.relpath(nl, ROOT),
        "total_logic_area_um2": round(total, 1),
        "blocks": {k: {"area_um2": round(v, 1),
                       "cells": block_cells[k],
                       "share_of_logic": round(v / total, 4)
                       if "physical" not in k else None}
                   for k, v in sorted(block_area.items(),
                                      key=lambda kv: -kv[1])},
        "unclassified_examples": unresolved[:10],
    }


def main():
    dps = sys.argv[1:] or DPS
    out = {}
    for dp in dps:
        print(f"=== {dp} ===")
        r = analyze(dp)
        out[dp] = r
        for k, v in r["blocks"].items():
            share = f"{100*v['share_of_logic']:5.1f}%" \
                if v["share_of_logic"] is not None else "  --  "
            print(f"  {k:38s} {v['area_um2']:>12.1f} um2  {share}  "
                  f"{v['cells']:>6d} cells")
        print(f"  {'TOTAL logic':38s} {r['total_logic_area_um2']:>12.1f} um2")

    os.makedirs(REPORTS, exist_ok=True)
    with open(os.path.join(REPORTS, "breakdown.json"), "w") as f:
        json.dump(out, f, indent=2)
    with open(os.path.join(REPORTS, "breakdown.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["design_point", "block", "area_um2", "share_of_logic",
                    "cells"])
        for dp, r in out.items():
            for k, v in r["blocks"].items():
                w.writerow([dp, k, v["area_um2"], v["share_of_logic"],
                            v["cells"]])
    print("\nWrote hardware/reports/breakdown.{json,csv}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        blocks = []
        for r in out.values():
            for b in r["blocks"]:
                if "physical" not in b and b not in blocks:
                    blocks.append(b)
        fig, ax = plt.subplots(figsize=(9, 5))
        xs = range(len(out))
        bottom = [0.0] * len(out)
        cmap = plt.get_cmap("tab20")
        for bi, b in enumerate(blocks):
            vals = [r["blocks"].get(b, {}).get("area_um2", 0.0)
                    for r in out.values()]
            ax.bar(xs, vals, bottom=bottom, label=b, color=cmap(bi % 20))
            bottom = [a + v for a, v in zip(bottom, vals)]
        ax.set_xticks(list(xs))
        ax.set_xticklabels(list(out.keys()), rotation=20)
        ax.set_ylabel("logic cell area (um2)")
        ax.set_title("Per-block area breakdown (signoff netlist, nom_tt lib)")
        ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(REPORTS, "breakdown.png"), dpi=160)
        print("Wrote hardware/reports/breakdown.png")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
