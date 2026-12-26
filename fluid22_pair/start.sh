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
old=compare/phys-liquid-runs/fluid22-pair-v1/.queue.lock
if [[ "${1:-}" == "--stop-v1" ]]; then
    [[ $# == 1 ]] || { echo "Use --stop-v1 by itself." >&2; exit 1; }
    if [[ -f "$old" ]] && ! flock -n "$old" true; then
        # Both generations use FD 8. Only signal this checkout's v1 processes.
        # Stop the dispatcher first so a failed worker cannot trigger the next job.
        for role in run worker report; do
            for fd in /proc/[0-9]*/fd/8; do
                [[ "$fd" -ef "$old" ]] || continue
                proc=${fd%/fd/8}
                [[ "$proc/cwd" -ef "$PWD" ]] || continue
                mapfile -d '' -t argv <"$proc/cmdline" || continue
                [[ ${argv[0]:-} == "$py" && "${argv[*]:1:4}" == "-B -u -m fluid22_pair.$role" ]] || continue
                [[ "$fd" -ef "$old" ]] || continue
                echo "Stopping v1 $role PID ${proc##*/}"
                kill -TERM "${proc##*/}" || [[ ! -e "$proc" ]]
            done
        done
        flock -w 30 "$old" true || { echo "v1 is still locked. Check its processes." >&2; exit 1; }
    fi
    echo "v1 is idle. Existing checkpoints retained."
    exit 0
fi
if [[ -f "$old" ]] && ! flock -n "$old" true; then
    echo "The v1 queue is still running. Stop it before starting v2." >&2
    exit 1
fi
out=compare/phys-liquid-runs/fluid22-pair-v2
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
