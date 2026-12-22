#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
if [[ ! -x "$py" ]]; then
  echo "Set PYTHON_BIN to the full path of the scdata-v3 Python executable" >&2
  exit 1
fi
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
if [[ "${1:-}" == "--background" ]]; then
  shift
  log="$PWD/compare/phys-liquid-runs/fluid19-v1/queue.log"
  mkdir -p "$(dirname "$log")"
  printf '\n%s  fluid19 %s\n' "$(date -Is)" "$*" >>"$log"
  nohup "$py" -B -u -m fluid19.run "$@" >>"$log" 2>&1 </dev/null &
  echo "PID $!   tail -f '$log'"
else
  exec "$py" -B -u -m fluid19.run "$@"
fi
