#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
[[ -x "$py" ]] || { echo "Set PYTHON_BIN to your scdata-v3 Python" >&2; exit 1; }
r="$PWD/compare/.physliquid-runtime"
export PYTHONPATH="$r/added_networks/python:$PWD/compare/.pugaussian-runtime/python:$r/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export OUT_DIR="${OUT_DIR:-$PWD/compare/phys-liquid-runs/fluid24-noise-v1}"
mkdir -p -- "$OUT_DIR"
exec 8>>"$OUT_DIR/.queue.lock"
flock -n 8 || { echo "Queue active. See $OUT_DIR/run.log" >&2; exit 1; }
for arg in "$@"; do
    case "$arg" in
        --out|--out=*) echo "Use OUT_DIR to customize the output and lock directory" >&2; exit 2 ;;
    esac
done
if [[ "${1:-}" == "--background" ]]; then
    shift
    log="$OUT_DIR/run.log"
    printf '\n%s  fluid24_server %s\n' "$(date -Is)" "$*" >>"$log"
    nohup "$py" -B -u -m fluid24_server.run "$@" >>"$log" 2>&1 </dev/null &
    pid=$!
    echo "$pid" > "$OUT_DIR/run.pid"
    echo "PID $pid  tail -n 60 -f $log"
else
    exec "$py" -B -u -m fluid24_server.run "$@"
fi
