#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
if [[ ! -x "$py" ]]; then py=$(command -v python3); fi
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
base="$PWD/compare/phys-liquid-runs/weld5c-ablation-v1"
for arg in "$@"; do
    if [[ "$arg" == --fresh ]]; then base="$base-fresh"; fi
done
if [[ "${1:-}" == --background ]]; then
    shift
    mkdir -p "$base"
    nohup bash weld5c_ablation/start.sh "$@" >>"$base/queue.log" 2>&1 </dev/null &
    echo "PID $!   log: $base/queue.log"
    echo "tail -f '$base/queue.log'"
    exit 0
fi
echo "Weld5C ablation $(date -Is)  $py"
exec "$py" -B -u weld5c_ablation/run.py "$@"
