#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
r="$PWD/compare/.physliquid-runtime"
n="$r/new_two_networks"
py="$n/venv/bin/python"
[[ -x "$py" && -f "$n/_emd_ext/_emd.so" ]] || {
    echo "Missing new_two_networks venv or compiled _emd_ext/_emd.so" >&2
    exit 1
}
export PYTHONPATH="$n:$r/added_networks/python:$PWD/compare/.pugaussian-runtime/python:$r/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
out=compare/phys-liquid-runs/fluid22-pair-v1
mkdir -p "$out"
log="$out/run.log"
exec 8>"$out/.queue.lock"
flock -n 8 || { echo "Already running. See $log" >&2; exit 1; }
export FLUID22_LOCK=8
if [[ "${1:-}" == "--background" ]]; then
    shift
    printf '\n%s  fluid22_pair %s\n' "$(date -Is)" "$*" >>"$log"
    nohup "$py" -B -u -m fluid22_pair.run "$@" >>"$log" 2>&1 </dev/null &
    printf '%s\n' "$!" >"$out/run.pid"
    echo "PID $!  tail -f $log"
else
    exec "$py" -B -u -m fluid22_pair.run "$@"
fi
