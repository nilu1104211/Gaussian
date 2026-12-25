#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
[[ -x "$py" ]] || { echo "Set PYTHON_BIN to an executable Python. Missing $py" >&2; exit 1; }
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

out=compare/phys-liquid-runs/fluid-ablation-v1
args=()
background=0
check=0
for arg in "$@"; do
    case "$arg" in
        --background) background=1 ;;
        --check-only) check=1 ;;
        --help|-h) exec "$py" -B -u -m fluid_ablation.run --help ;;
        *) args+=("$arg") ;;
    esac
done
mkdir -p "$out"
exec 9>"$out/.launch.lock"
flock -n 9 || { echo "A fluid ablation launch is already active." >&2; exit 1; }

if (( check )); then
    exec "$py" -B -u -m fluid_ablation.run --check-only "${args[@]}"
fi
# The short check runs in a separate interpreter, before the actual training run.
job=("$py" -B -u -m fluid_ablation.run "${args[@]}")
if (( background )); then
    log="$out/run.log"
    printf '\n%s  Phys-Liquid %s\n' "$(date -Is)" "${args[*]}" >>"$log"
    nohup bash -c 'set -e; "$@" --check-only; exec "$@"' fluid-ablation "${job[@]}" >>"$log" 2>&1 </dev/null &
    pid=$!
    printf '%s\n' "$pid" >"$out/run.pid"
    printf 'PID %s    tail -f %q\n' "$pid" "$log"
else
    "${job[@]}" --check-only
    exec "${job[@]}"
fi
