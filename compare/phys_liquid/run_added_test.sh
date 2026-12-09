#!/usr/bin/env bash
# Run manually on the Linux training server inside the existing scdata-v3 environment.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
PYTHON=${PYTHON:-python}
DATA=${FLUID_TEST_DATA:-"$(dirname "$ROOT")/fluid_resampling/processed/test_full_boundary_2048_8192_v1"}
RUN=${FLUID_TEST_RUN:-"$ROOT/compare/phys-liquid-runs/20261209_fluid_added_three_best"}
WORKERS=${FLUID_TEST_WORKERS:-4}
export PYTHONPATH="$ROOT/compare/.physliquid-runtime/added_networks/python:$ROOT/compare/.pugaussian-runtime/python:$ROOT/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$RUN"
printf 'Python: %s\nData: %s\nOutput: %s\n' "$PYTHON" "$DATA" "$RUN"

# Check all three paths before spending time on the complete split.
for model in PSCU PU-DT PU-GAT; do
    "$PYTHON" -u -B compare/phys_liquid/infer_added.py \
        --model "$model" --data "$DATA" --run "$RUN/smoke" --limit 1 --resume \
        2>&1 | tee "$RUN/$model-smoke.log"
done
for model in PSCU PU-DT PU-GAT; do
    "$PYTHON" -u -B compare/phys_liquid/infer_added.py \
        --model "$model" --data "$DATA" --run "$RUN" --resume \
        2>&1 | tee -a "$RUN/$model-inference.log"
done
"$PYTHON" -u -B compare/phys_liquid/evaluate_main_metrics.py \
    --data "$DATA" --run "$RUN" --models PSCU PU-DT PU-GAT --workers "$WORKERS" \
    2>&1 | tee -a "$RUN/metrics-main-three.log"
printf '\nResults: %s/metrics_main_three/summary.csv\n' "$RUN"
