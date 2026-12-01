#!/usr/bin/env bash
# quarantine_stale_power.sh — move pre-Stage-B power data out of the way.
#
# WHY: Stage B changed the RTL (Δt port, reordered schedule, compute elision,
# restructured blend, padded ROMs), so every power measurement taken before it
# is invalid. Those reports are still readable by summarize_power_multi.py and
# scrape_ppa.py, which would silently mix July power numbers into an August
# PPA table — new area and timing next to old power, with nothing marking the
# difference. Empty is honest; stale is not.
#
# Files are MOVED, not deleted: they remain the evidence behind the
# vectorless-vs-annotated gap result and the R5-8 duty-cycle scenario, both of
# which are valid measurements OF the pre-Stage-B build.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
R="$ROOT/hardware/reports"
DEST="$R/stale_pre_stageB"
mkdir -p "$DEST"

moved=0
for f in "$R"/power_multi_*.rpt "$R"/power_*.rpt \
         "$R"/power_workload.csv "$R"/power_workload.json; do
  [ -e "$f" ] || continue
  case "$f" in *stale_pre_stageB*) continue;; esac
  mv "$f" "$DEST/"
  echo "quarantined $(basename "$f")"
  moved=$((moved + 1))
done

cat > "$DEST/README.md" <<'EOF'
# Pre-Stage-B power data (superseded 2026-08-13)

These measurements were taken on the RTL as it stood before the Stage B
mechanisms landed (M1 log-domain Δt operand, M4 gate-rail elision, M2
single-multiply blend, padded weight ROMs, clock gating). The netlists they
were measured on no longer exist, so they cannot be reproduced from the
current tree.

They are kept because two published results are valid measurements *of that
build* and cite them directly:

- the vectorless-vs-annotated power gap (4–67× at the same nom-tt corner,
  which also reordered design points), and
- the R5-8 leakage / duty-cycled deployment scenario.

They must NOT be used for any current PPA table. `scrape_ppa.py` and
`summarize_power_multi.py` read `hardware/reports/`, so leaving them in place
would have silently mixed July power numbers into an August table.
EOF

echo "moved $moved file(s) -> hardware/reports/stale_pre_stageB/"
