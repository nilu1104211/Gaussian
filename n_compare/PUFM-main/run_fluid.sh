#!/usr/bin/env bash
# Run after git pull in the Gaussian checkout. This script stays in the foreground.
set -euo pipefail
cd "$(dirname "$0")/../.."
py="${PYTHON:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
runner=n_compare/PUFM-main/run_fluid.py
out=compare/phys-liquid-runs/fluid12-pufm
b=compare/phys-liquid-runs/fluid10-bcd/B/test/B-scratch-e50-half
mkdir -p "$out"
exec 9>"$out/launcher.lock"
flock -n 9 || { echo "A PUFM job is already active in $out" >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "PUFM start $(date -Is) $(git rev-parse --short HEAD) Python $py"
echo "Running full-batch GPU and data checks first"
"$py" -u "$runner" smoke "$@"
echo "Checks passed. Starting or resuming formal training"
"$py" -u "$runner" train "$@"
"$py" -u "$runner" test "$@"
if [[ -f "$b/provenance.json" && -f "$b/status.json" && -d "$b/predictions" ]] &&
   [[ "$(find "$b/predictions" -name 'fluid_mesh_*.npz' | wc -l)" -eq 732 ]] &&
   [[ "$(find "$b/predictions" -name 'fluid_mesh_*.xyz' | wc -l)" -eq 732 ]]; then
    echo "Recomputing shared metrics with B"
    "$py" -u "$runner" metrics --with-b "$@"
else
    echo "Full B predictions absent. Evaluating PUFM alone."
    "$py" -u "$runner" metrics "$@"
fi
echo "PUFM complete $(date -Is)"
