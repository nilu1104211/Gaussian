#!/usr/bin/env bash
# Run from the server checkout. Each Python process owns the GPU in turn.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
python_bin="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
data_root="${DATA_ROOT:-/home/zk/fluid_resampling}"
patches="$data_root/processed/training_patches_256_1024_v1"
test_data="$data_root/processed/test_full_boundary_2048_8192_v1"
training="$repo/compare/phys-liquid-training-runs"
pu_run="$training/pucrn-fluid-v2"
grad_run="$training/gradpu-step50-v2"
output="$repo/compare/phys-liquid-runs/pucrn-gradpu-v2"
pu="our/PUCRN-Fluid"
fluid="compare/phys_liquid"

export PYTHONPATH="$repo/compare/.pugaussian-runtime/python:$repo/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$output"
exec 9>"$output/pipeline.lock"
flock -n 9 || { echo "The v2 queue is already running" >&2; exit 1; }

echo "PUCRN-Fluid v2: consensus, three-stage CD, FPS"
pu_args=(--patches "$patches" --variant consensus --batch-size 64 --seed 42 --val-every 5 --backend reference --resume)
"$python_bin" -B -u "$pu/train_fluid_v2.py" "${pu_args[@]}" --output "$pu_run/smoke" --smoke
"$python_bin" -B -u "$pu/train_fluid_v2.py" "${pu_args[@]}" --output "$pu_run/consensus" --epochs 100
"$python_bin" -B -u "$pu/infer_unified_v2.py" --training "$pu_run/consensus" --data "$test_data" --run "$output" --merge fps

echo "Grad-PU: full-frame step 50, best over 60 epochs"
"$python_bin" -B -u "$fluid/train_gradpu_v2.py" --data-root "$data_root" --patch-root "$patches" \
    --run-dir "$grad_run" --native-profile pu1k --epochs 60 --batch-size 32 --resume
"$python_bin" -B -u "$fluid/infer_gradpu_v2.py" --training-run "$grad_run" --data "$test_data" --run "$output" --resume

echo "Unified eight-metric evaluation of both new predictions"
"$python_bin" - "$output" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
sources = {name: str(root / name) for name in ("PUCRN-Fluid-v2", "Grad-PU-step50")}
(root / "prediction_sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
PY
"$python_bin" -B -u "$fluid/unified_metrics.py" --data "$test_data" --sources "$output/prediction_sources.json" \
    --output "$output/metrics" --workers 4
echo "Finished: $output/metrics/summary.csv"
