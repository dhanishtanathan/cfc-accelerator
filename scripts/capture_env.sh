#!/usr/bin/env bash
# capture_env.sh — R5-13: record every tool version the flow actually uses.
# Must run the EDA queries from inside nix-shell, so it enters it itself.
# Output: docs/environment_versions.txt
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/docs/environment_versions.txt"

{
  echo "# Environment capture — $(date -u +'%Y-%m-%dT%H:%M:%SZ')"
  echo "# repo commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null)"
  echo "# repo dirty:  $(git -C "$ROOT" status --porcelain | wc -l) file(s) modified"
  echo
  echo "## host"
  uname -a
  echo "wsl: ${WSL_DISTRO_NAME:-n/a}"
  echo
  echo "## python side (cfc-env)"
  # shellcheck disable=SC1091
  if [ -f "$HOME/cfc-env/bin/activate" ]; then
    . "$HOME/cfc-env/bin/activate"
    python --version
    python - <<'PY'
for m in ("torch", "numpy", "pandas", "matplotlib", "ncps"):
    try:
        mod = __import__(m)
        print(f"{m} {getattr(mod, '__version__', 'unknown')}")
    except Exception as e:
        print(f"{m} NOT AVAILABLE ({e.__class__.__name__})")
PY
    deactivate 2>/dev/null || true
  else
    echo "cfc-env not found"
  fi
  echo
  echo "## simulation / lint (outside nix-shell)"
  iverilog -V 2>&1 | head -1
  verilator --version 2>&1 | head -1
  echo
  echo "## PDK (volare)"
  ls -d "$HOME"/.volare/volare/sky130/versions/* 2>/dev/null \
    | sed 's#.*/#sky130 version hash: #'
  echo
  echo "## nix flake lock (openlane2)"
  sha256sum "$HOME/openlane2/flake.lock" 2>/dev/null
  git -C "$HOME/openlane2" rev-parse HEAD 2>/dev/null \
    | sed 's/^/openlane2 repo commit: /'
} > "$OUT"

# EDA versions must come from inside the nix-shell the flow uses
( cd "$HOME/openlane2" && nix-shell --run '
    echo
    echo "## EDA toolchain (inside nix-shell)"
    openlane --version 2>&1 | head -3
    yosys -V 2>&1 | head -1
    openroad -version 2>&1 | head -2
    sta -version 2>&1 | head -1
    magic --version 2>&1 | head -1
    netgen -batch quit 2>&1 | head -2
    klayout -v 2>&1 | head -1
  ' ) >> "$OUT" 2>&1

echo "wrote $OUT"
