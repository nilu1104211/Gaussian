#!/usr/bin/env bash
# Usage: bash compare/phys_liquid/run_gradpu_step_sweep_e60.sh [--background] [--smoke]
# Repeating the command resumes the same validation run. No training or test data.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
data="${DATA_ROOT:-/home/zk/fluid_resampling}/processed/val_full_boundary_2048_8192_v1"
archive="$repo/compare/phys-liquid-training-runs/fluid6/gradpu-step50/Grad-PU"
checkpoint="${GRADPU_E60:-$archive/checkpoints/epoch_060.pth}"
out="${GRADPU_SWEEP_OUT:-$repo/compare/phys-liquid-runs/gradpu-fluid6-e60-step-val}"
export PYTHONPATH="$repo/compare/.pugaussian-runtime/python:$repo/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

background=0
smoke=0
for flag in "$@"; do
    case "$flag" in
        --background) background=1 ;;
        --smoke) smoke=1 ;;
        *) echo "Usage: bash $0 [--background] [--smoke]" >&2; exit 2 ;;
    esac
done
[[ -x "$py" ]] || { echo "Python executable not found: $py" >&2; exit 1; }
for file in "$checkpoint" "$data/sample_manifest.csv" "compare/phys_liquid/gradpu_step_sweep_e60.py"; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done

cmd=("$py" -B -u compare/phys_liquid/gradpu_step_sweep_e60.py
     --checkpoint "$checkpoint" --data "$data" --output "$out")
if (( smoke )); then
    cmd+=(--smoke)
    out="$out/smoke"
fi
mkdir -p "$out"
if (( background )); then
    nohup "${cmd[@]}" >> "$out/run.log" 2>&1 < /dev/null &
    echo "Grad-PU epoch 60 | PID $! | log: $out/run.log"
    echo "tail -f \"$out/run.log\""
else
    exec "${cmd[@]}"
fi
