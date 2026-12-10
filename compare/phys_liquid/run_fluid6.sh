#!/usr/bin/env bash
# Three independent 50-epoch PU runs and one 60-epoch Grad-PU archive on one GPU.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
data="${DATA_ROOT:-/home/zk/fluid_resampling}"
patches="$data/processed/training_patches_256_1024_v1"
training="$repo/compare/phys-liquid-training-runs"
experiments="$training/fluid6"
v1="$training/pucrn-fluid-v1/consensus"
out="$repo/compare/phys-liquid-runs/fluid6"
pu="our/PUCRN-Fluid"
fluid="compare/phys_liquid"
variants=(same_sheet surface_refine sheet_refine)
names=(PUCRN-Fluid-v1 PUCRN-same_sheet PUCRN-surface_refine PUCRN-sheet_refine)
export PYTHONPATH="$repo/compare/.pugaussian-runtime/python:$repo/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$out" "$experiments"
exec 9>"$out/pipeline.lock"
flock -n 9 || { echo "Fluid6 queue already running" >&2; exit 1; }

for file in "$py" "$v1/best.pth" "$v1/last.pth" "$patches/manifest.json" \
            "$data/processed/val_full_boundary_2048_8192_v1/sample_manifest.csv" \
            "$data/processed/test_full_boundary_2048_8192_v1/sample_manifest.csv"; do
    [[ -f "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done

predict_pu() {
    local split="$1" name folder i
    for i in "${!names[@]}"; do
        name="${names[$i]}"
        if [[ "$i" == 0 ]]; then folder="$v1"; else folder="$experiments/${variants[$((i-1))]}"; fi
        "$py" -B -u "$pu/infer_unified_v2.py" --training "$folder" --name "$name" --merge anchored \
            --data "$data/processed/${split}_full_boundary_2048_8192_v1" --split "$split" --run "$out/$split"
    done
}

evaluate_split() {
    local split="$1"
    shift
    "$py" - "$out/$split" "$@" <<'PY'
import json
import sys
from pathlib import Path
folder = Path(sys.argv[1])
sources = {name: str(folder/name) for name in sys.argv[2:]}
(folder/"prediction_sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
PY
    "$py" -B -u "$fluid/unified_metrics.py" --split "$split" \
        --data "$data/processed/${split}_full_boundary_2048_8192_v1" --sources "$out/$split/prediction_sources.json" \
        --output "$out/$split/metrics" --workers 4
    echo "Completed $out/$split/metrics/summary.csv"
}

for variant in "${variants[@]}"; do
    echo "Training $variant for 50 epochs"
    "$py" -B -u "$pu/train_fluid6.py" --variant "$variant" --patches "$patches" --epochs 50 \
        --batch-size 64 --seed 42 --output "$experiments/$variant" --resume
done
predict_pu val
for control in half_normal surface_residual; do
    "$py" -B -u "$pu/infer_unified_v2.py" --training "$v1" --name "v1-frozen-$control" \
        --merge anchored --v1-control "$control" --split val \
        --data "$data/processed/val_full_boundary_2048_8192_v1" --run "$out/val"
done
evaluate_split val "${names[@]}" v1-frozen-half_normal v1-frozen-surface_residual

echo "Training Grad-PU for 60 epochs with per-epoch inference weights"
"$py" -B -u "$fluid/train_gradpu_archive.py" --data-root "$data" --patch-root "$patches" \
    --run-dir "$experiments/gradpu-step50" --epochs 60 --batch-size 32 --resume
predict_pu test
"$py" -B -u "$fluid/infer_gradpu_v2.py" --training-run "$experiments/gradpu-step50" \
    --data "$data/processed/test_full_boundary_2048_8192_v1" --run "$out/test" --resume
evaluate_split test "${names[@]}" Grad-PU-step50
