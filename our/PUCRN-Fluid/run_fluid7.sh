#!/usr/bin/env bash
# Train four independent 20-epoch arms, then evaluate against frozen epoch 100.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
processed="${DATA_ROOT:-/home/zk/fluid_resampling}/processed"
out="${FLUID7_OUT:-$repo/compare/phys-liquid-runs/fluid7}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$repo/compare/.pugaussian-runtime/python:$repo/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$out"
exec 9>"$out/queue.lock"
flock -n 9 || { echo "fluid7 queue already running"; exit 1; }
for file in "$repo/compare/phys-liquid-training-runs/pucrn-fluid-v1/consensus/best.pth" \
            "$processed/training_patches_256_1024_v1"/{manifest.json,train.h5,val.h5} \
            "$processed"/{train,val}_full_boundary_2048_8192_v1/sample_manifest.csv; do
    [[ -r "$file" ]] || { echo "Missing fluid7 input: $file"; exit 1; }
done
"$py" -B -c 'import h5py, numpy, open3d, scipy, torch; assert torch.cuda.is_available(), "CUDA is unavailable"'
for arm in L0 L1 L2 L3; do
    "$py" -B -u "$here/fluid7_train.py" --processed "$processed" --output "$out" --arm "$arm" \
        --batch-size "${BATCH_SIZE:-16}"
done
"$py" -B -u "$here/fluid7_validate.py" --processed "$processed" --output "$out" --workers "${VAL_WORKERS:-2}"
