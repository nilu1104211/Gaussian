#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
if [[ ! -x "$py" ]]; then
    echo "Python not found: $py. Set PYTHON_BIN to the full path of the Python executable." >&2
    exit 1
fi
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
background=0
if [[ "${1:-}" == --background ]]; then
    background=1
    shift
fi
case "${1:-}" in
    weld|fluid|both) ;;
    *) echo 'Usage: bash fluid18_refine/start.sh [--background] weld|fluid|both [--smoke | --epochs 20]' >&2; exit 2 ;;
esac
if (( background )); then
    log="$PWD/compare/phys-liquid-runs/fluid18-refine-v1/$1.log"
    mkdir -p "$(dirname "$log")"
    printf '\n%s  %s  %s\n' "$(date -Is)" "$(git rev-parse --short HEAD)" "$*" >> "$log"
    nohup "$py" -B -u -m fluid18_refine.train "$@" >> "$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
else
    exec "$py" -B -u -m fluid18_refine.train "$@"
fi
