#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
if [[ ! -x "$py" ]]; then py=$(command -v python3); fi
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
if [[ "${1:-}" == --background ]]; then
    shift
    log="$PWD/compare/phys-liquid-runs/weld5c-proj-v1/queue.log"
    mkdir -p "$(dirname "$log")"
    nohup bash weld5c_proj/start.sh "$@" >>"$log" 2>&1 </dev/null &
    echo "Weld projection queue PID $!   log: $log"
    echo "tail -f '$log'"
    exit 0
fi
echo "Weld projection $(date -Is)  $(git rev-parse --short HEAD)  $py"
exec "$py" -B -u weld5c_proj/run.py "$@"
