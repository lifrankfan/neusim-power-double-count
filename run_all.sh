#!/usr/bin/env bash
# Regenerate every result in this repo, and write them to RESULTS.txt. Under a minute.
# Runs no sweep script. Steps 2 and 3 git-apply patches/fix-double-multiply.patch
# to $NEUSIM_HOME and revert it in a finally, so start from a clean NeuSim tree.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export NEUSIM_HOME="${NEUSIM_HOME:-$(cd "$HERE/.." && pwd)/NeuSim}"
cd "$HERE"

# Find an interpreter, then check it can actually import what the two trees need.
if [ -z "${PY:-}" ]; then
  for c in python python3; do command -v "$c" >/dev/null 2>&1 && { PY="$c"; break; }; done
fi
command -v "${PY:-}" >/dev/null 2>&1 || {
  echo "No Python found. Point PY at one:  PY=/path/to/python ./run_all.sh"; exit 1; }

MISSING=$("$PY" - <<'EOF'
import importlib.util
need = {"pydantic": "pydantic", "absl": "absl-py", "numpy": "numpy", "cython": "Cython==3.0.11"}
print(" ".join(pkg for mod, pkg in need.items()
                if importlib.util.find_spec(mod) is None))
EOF
)
if [ -n "$MISSING" ]; then
  echo "$PY is missing: $MISSING"
  echo
  echo "  Activate the environment that has them:"
  echo "      conda activate neusim"
  echo "  or create one:"
  echo "      conda create -n neusim python=3.12 && conda activate neusim"
  echo "      pip install pydantic absl-py numpy Cython==3.0.11"
  echo "  or point PY at an interpreter that has them:"
  echo "      PY=/path/to/python ./run_all.sh"
  echo
  echo "  (Cython is needed only because the frozen artifact imports it to test"
  echo "   cython.compiled; NeuSim itself does not use it.)"
  exit 1
fi
[ -d "$NEUSIM_HOME/neusim" ] || {
  echo "no NeuSim at $NEUSIM_HOME (override with NEUSIM_HOME=...)"; exit 1; }
[ -d "$HERE/artifact/ReGate/trace_util" ] || {
  echo "artifact/ReGate is empty. It is a git submodule:"
  echo "    git submodule update --init"
  exit 1; }

PM=neusim/npusim/backend/power_model.py
git -C "$NEUSIM_HOME" diff --quiet -- "$PM" || {
  echo "$NEUSIM_HOME/$PM has local changes. Restore it first:"
  echo "  git -C $NEUSIM_HOME checkout -- $PM"; exit 1; }
trap 'git -C "$NEUSIM_HOME" checkout -- "$PM" 2>/dev/null || true' EXIT

# Everything below also lands in RESULTS.txt, with the colour codes stripped, so
# the committed copy is what a reader sees without running anything.
RESULTS="$HERE/RESULTS.txt"
exec > >(tee >(sed -u 's/\x1b\[[0-9;]*m//g' > "$RESULTS")) 2>&1

step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }

printf 'NeuSim %s   frozen artifact %s\n' \
  "$(git -C "$NEUSIM_HOME" rev-parse --short HEAD)" \
  "$(git -C "$HERE" ls-files -s artifact/ReGate | awk '{print substr($2,1,7)}')"

step "1/3  Chip arithmetic - reproduces the paper's ranges without running a simulator"
"$PY" chip_power_shares.py

step "2/3  Comparison - one decode config through artifact, stock NeuSim, patched NeuSim"
"$PY" run_workload.py --compare

step "3/3  Isolation - 7 chips x 5 gating configs x 4 operators x 12 fields"
cd isolation
"$PY" measure_artifact.py                   > out_artifact.json
"$PY" measure_neusim.py --mode stock        > out_neusim_stock.json
"$PY" measure_neusim.py --mode dvfs         > out_neusim_dvfs.json
"$PY" measure_neusim_patched.py             > out_neusim_patched.json
"$PY" compare_power_models.py
cd ..

printf '\n\033[1mdone\033[0m  measurements in isolation/\n'
