#!/usr/bin/env bash
# From the repo root: bash compare/phys_liquid/run_gradpu_step153.sh --background
# Repeat the same command to resume cached validation, prediction and metrics.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
data="${GRADPU_PROCESSED:-${DATA_ROOT:-/home/zk/fluid_resampling}/processed}"
archive="${GRADPU_ARCHIVE:-$repo/compare/phys-liquid-training-runs/fluid6/gradpu-step50/Grad-PU}"
out="${GRADPU_STEP153_OUT:-$repo/compare/phys-liquid-runs/gradpu-fluid6-step153}"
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
[[ -x "$py" ]] || { echo "Python not found: $py" >&2; exit 1; }
files=("$archive/checkpoint_index.json" "$archive/config.json" "$archive/manifest.json"
       "$archive/status.json" "$data/val_full_boundary_2048_8192_v1/sample_manifest.csv"
       compare/phys_liquid/{gradpu_step153,gradpu_step_sweep_e60,unified_metrics}.py)
cmd=("$py" -B -u compare/phys_liquid/gradpu_step153.py --archive "$archive"
     --processed "$data" --output "$out" --workers "${METRIC_WORKERS:-4}")
if (( smoke )); then
    cmd+=(--smoke)
    out="$out/smoke"
else
    files+=("$data/test_full_boundary_2048_8192_v1/sample_manifest.csv")
fi
for file in "${files[@]}" "$archive"/checkpoints/epoch_{001..060}.pth; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
mkdir -p "$out"
if (( background )); then
    nohup "${cmd[@]}" >> "$out/run.log" 2>&1 < /dev/null &
    echo "Grad-PU step 153 | PID $! | output: $out"
    echo "tail -n 30 -f \"$out/run.log\""
else
    exec "${cmd[@]}"
fi
