#!/usr/bin/env bash
# collect_runs.sh — normalize OpenLane run locations to hardware/runs/<dp>/ppa.
#
# OpenLane places its run directory next to the config file
# (hardware/configs/<dp>/runs/<tag>). Everything downstream — scrape_ppa.py,
# breakdown.py, run_gl_power_multi.sh — reads hardware/runs/<dp>/ppa. This
# script moves completed runs into that layout and leaves a symlink behind so
# a re-run of the same design point lands in the right place directly.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1

for cfg in hardware/configs/*/; do
  dp="$(basename "$cfg")"
  src="$cfg/runs"
  [ -d "$src" ] || continue
  [ -L "$src" ] && continue                      # already a symlink
  dst="hardware/runs/$dp"
  mkdir -p "$dst"
  for tag in "$src"/*/; do
    [ -d "$tag" ] || continue
    t="$(basename "$tag")"
    rm -rf "${dst:?}/$t"
    mv "$tag" "$dst/$t"
    echo "moved $tag -> $dst/$t"
  done
  rmdir "$src" 2>/dev/null && ln -s "../../runs/$dp" "$src" \
    && echo "linked $src -> ../../runs/$dp"
done
