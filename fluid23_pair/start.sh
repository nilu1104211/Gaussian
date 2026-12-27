#!/usr/bin/env bash
# Serialize with the previous two-model queue without terminating any job.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
[[ -x "$py" ]] || { echo "Set PYTHON_BIN to the scdata-v3 Python path" >&2; exit 1; }
r="$PWD/compare/.physliquid-runtime"
export PYTHONPATH="$r/added_networks/python:$PWD/compare/.pugaussian-runtime/python:$r/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
unset FLUID22_LOCK
runs="$PWD/compare/phys-liquid-runs"
out="$runs/fluid23-pair-v1"
mkdir -p "$out" "$runs/fluid22-pair-v2"
exec 8>>"$out/.queue.lock"
flock -n 8 || { echo "fluid23 already active. See $out/run.log" >&2; exit 1; }
exec 9>>"$runs/fluid22-pair-v2/.queue.lock"
flock -n 9 || { echo "fluid22 v2 still active. Wait for it to finish." >&2; exit 1; }
old="$runs/fluid22-pair-v1/.queue.lock"
if [[ -f "$old" ]] && ! flock -n "$old" true; then
    echo "fluid22 v1 still active. Wait for it to finish." >&2
    exit 1
fi
export FLUID23_LOCK=8
if [[ "${1:-}" == "--background" ]]; then
    shift
    log="$out/run.log"
    printf '\n%s  fluid23_pair %s\n' "$(date -Is)" "$*" >>"$log"
    nohup "$py" -B -u -m fluid23_pair.run "$@" >>"$log" 2>&1 </dev/null &
    echo "$!" > "$out/run.pid"
    echo "PID $!  tail -n 50 -f $log"
else
    exec "$py" -B -u -m fluid23_pair.run "$@"
fi
