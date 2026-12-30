#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
[[ -x "$py" ]] || { echo "Python missing: $py" >&2; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OUT_DIR="${OUT_DIR:-$PWD/compare/phys-liquid-runs/fluid25-ligapu-4x-v1}"
mkdir -p -- "$OUT_DIR"
exec 8>>"$OUT_DIR/.queue.lock"
flock -n 8 || { echo "LiGAPU already running in $OUT_DIR" >&2; exit 1; }
export LIGAPU_QUEUE_LOCK=8
if [[ "${1:-}" == "--background" ]]; then
    shift
    log="$OUT_DIR/run.log"
    printf '\n%s  LiGAPU 4x  %s\n' "$(date -Is)" "$*" >>"$log"
    nohup "$py" -B -u -m fluid25_ligapu.server "$@" >>"$log" 2>&1 </dev/null &
    pid=$!
    echo "$pid" > "$OUT_DIR/run.pid"
    echo "PID $pid  tail -n 50 -f $log"
else
    exec "$py" -B -u -m fluid25_ligapu.server "$@"
fi
