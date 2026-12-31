#!/usr/bin/env bash
set -euo pipefail
package="$(basename -- "$(dirname -- "$(realpath -- "$0")")")"
cd -- "$(dirname -- "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
[[ -x "$py" ]] || { echo "Set PYTHON_BIN to the scdata-v3 Python executable" >&2; exit 1; }
r="$PWD/compare/.physliquid-runtime"
export LIGAPU_ORIG_PYTHONPATH="${PYTHONPATH:-}"
export PYTHONPATH="$r/added_networks/python:$PWD/compare/.pugaussian-runtime/python:$r/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export OUT_DIR="${OUT_DIR:-$PWD/compare/phys-liquid-runs/fluid26-noise9-v1}"
mkdir -p -- "$OUT_DIR"
exec 8>>"$OUT_DIR/.queue.lock"
flock -n 8 || { echo "Queue already active in $OUT_DIR" >&2; exit 1; }
export FLUID26_LOCK=8
if [[ "${1:-}" == "--background" ]]; then
    shift
    log="$OUT_DIR/run.log"
    printf '\n%s  %s %s\n' "$(date -Is)" "$package" "$*" >>"$log"
    nohup "$py" -B -u -m "$package.run" "$@" >>"$log" 2>&1 </dev/null &
    pid=$!
    echo "$pid" > "$OUT_DIR/run.pid"
    echo "PID $pid  tail -n 60 -f $log"
else
    exec "$py" -B -u -m "$package.run" "$@"
fi
