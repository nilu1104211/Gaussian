#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
[[ -x "$py" ]] || { echo "Missing $py. Set PYTHON_BIN to the scdata-v3 interpreter." >&2; exit 1; }
if (( $# > 1 )) || [[ $# == 1 && "$1" != --background ]]; then
    echo "Usage: bash ablation_queue/start.sh [--background]" >&2
    exit 2
fi
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
out=compare/phys-liquid-runs/ablation-queue-v1
mkdir -p -- "$out"
log="$out/run.log"
exec 8>"$out/.queue.lock"
flock -n 8 || { echo "Queue is already running. See $log" >&2; exit 1; }
job=("$py" -B -u -m ablation_queue.run)
if [[ ${1:-} == --background ]]; then
    printf '\n%s  weld -> fluid\n' "$(date -Is)" >>"$log"
    nohup "${job[@]}" >>"$log" 2>&1 </dev/null &
    pid=$!
    printf '%s\n' "$pid" >"$out/run.pid"
    printf 'PID %s    tail -n 40 -f %q\n' "$pid" "$log"
else
    exec "${job[@]}"
fi
