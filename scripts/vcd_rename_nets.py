"""
vcd_rename_nets.py — rewrite GLS VCD var names so OpenSTA can annotate them.

OpenSTA's read_vcd (2.6.0) matches VCD variable names against *pin* paths, not
net names, so a gate-level VCD (whose vars are nets: _0000_, u_cell.state[1],
...) only annotates the top-level ports. This script parses the post-layout
netlist, maps every net to its driver's output pin (inst/port), and rewrites
the VCD header accordingly:

    _0000_            ->  _3680_/X          (net -> driving cell output pin)
    \\u_cell.state[1]  ->  _4791_/Q
    clk, x_in, ...    ->  unchanged         (top-level ports are pins already)

Output-pin names per cell type come from the liberty file (direction: output),
so no hardcoded port list. The VCD body is streamed through untouched.

Usage: python3 vcd_rename_nets.py <netlist.nl.v> <liberty.lib> <in.vcd> <out.vcd>
"""

import re
import shutil
import sys


def liberty_output_pins(lib_path):
    """cell type -> set of output pin names."""
    outs = {}
    cell_re = re.compile(r'^\s*cell\s*\(\s*"?([\w\[\]]+)"?\s*\)')
    pin_re = re.compile(r'^\s*pin\s*\(\s*"?([\w\[\]]+)"?\s*\)')
    dir_re = re.compile(r'^\s*direction\s*:\s*"?(\w+)"?')
    cell = pin = None
    with open(lib_path) as f:
        for line in f:
            m = cell_re.match(line)
            if m:
                cell, pin = m.group(1), None
                outs.setdefault(cell, set())
                continue
            m = pin_re.match(line)
            if m:
                pin = m.group(1)
                continue
            m = dir_re.match(line)
            if m and cell and pin and m.group(1) == "output":
                outs[cell].add(pin)
    return outs


def netlist_driver_map(nl_path, outs):
    """net name (unescaped) -> 'inst/outputPort' of its driver."""
    with open(nl_path) as f:
        text = f.read()
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)

    drivers = {}
    # instances:  <celltype> <instname> ( .PORT(net) , ... ) ;
    inst_re = re.compile(r"\b(sky130_\w+)\s+(\\?\S+)\s*\(([^;]*)\)\s*;", re.S)
    conn_re = re.compile(r"\.\s*(\w+)\s*\(\s*([^)]*?)\s*\)")
    for m in inst_re.finditer(text):
        cell, inst, body = m.groups()
        cell_outs = outs.get(cell)
        if not cell_outs:
            continue  # fill/tap/decap or unknown: no signal outputs
        inst = inst.lstrip("\\")
        for port, net in conn_re.findall(body):
            if port in cell_outs and net:
                drivers[net.lstrip("\\")] = f"{inst}/{port}"
    return drivers


def rewrite_vcd(in_path, out_path, drivers):
    renamed = unmatched = 0
    with open(in_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            tok = line.split()
            if tok and tok[0] == "$var":
                # $var wire <w> <code> <name> [range] $end
                name = tok[4].lstrip("\\")
                if name in drivers:
                    tok[4] = drivers[name]
                    renamed += 1
                else:
                    tok[4] = name  # port (pin already) or undriven net
                    unmatched += 1
                fout.write(" ".join(tok) + "\n")
            else:
                fout.write(line)
            if tok and tok[0] == "$enddefinitions":
                break
        shutil.copyfileobj(fin, fout, 1 << 22)
    return renamed, unmatched


def main():
    nl, lib, vin, vout = sys.argv[1:5]
    outs = liberty_output_pins(lib)
    drivers = netlist_driver_map(nl, outs)
    renamed, unmatched = rewrite_vcd(vin, vout, drivers)
    print(f"vcd_rename_nets: {renamed} vars renamed to driver pins, "
          f"{unmatched} left as-is (ports/undriven)")


if __name__ == "__main__":
    main()
