#!/usr/bin/env bash
# Two independent v1 runs from random initialization. No test split is read.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
processed="${DATA_ROOT:-/home/zk/fluid_resampling}/processed"
out="${FLUID8_OUT:-$repo/compare/phys-liquid-runs/fluid8}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$repo/compare/.pugaussian-runtime/python:$repo/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9 || { echo "fluid8 queue already running"; exit 1; }
if (( $# )); then
    echo "Usage: bash run_fluid8.sh" >&2
    exit 2
fi
for file in "$processed/training_patches_256_1024_v1"/{manifest.json,train.h5,val.h5} \
            "$processed"/{train,val}_full_boundary_2048_8192_v1/sample_manifest.csv; do
    [[ -r "$file" ]] || { echo "Missing fluid8 input: $file" >&2; exit 1; }
done
export NUMEXPR_NUM_THREADS=1
"$py" -B -c 'import h5py, numpy, open3d, scipy, torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable")
print("GPU:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__)'
echo "Fluid8 | v1 from scratch | 100 epochs per arm | output=$out"
df -h "$out"
for arm in L4 L5; do
    echo "[$(date -Is)] Training $arm"
    "$py" -B -u "$here/fluid8_train.py" --processed "$processed" --output "$out" --arm "$arm" \
        --batch-size "${BATCH_SIZE:-64}" --seed 42
done
echo "[$(date -Is)] Validating every tenth checkpoint on the validation split"
"$py" -B -u "$here/fluid8_validate.py" --processed "$processed" --output "$out" --workers "${VAL_WORKERS:-2}"
echo "[$(date -Is)] Fluid8 completed"
