#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
[[ -x "$py" ]] || { echo "Set PYTHON_BIN to the scdata-v3 interpreter. Missing $py" >&2; exit 1; }
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

out=compare/phys-liquid-runs/weld-ablation-v1
background=0
args=()
for arg in "$@"; do
    case "$arg" in
        --background) background=1 ;;
        -h|--help) exec "$py" -B -m weld_ablation.run --help ;;
        *) args+=("$arg") ;;
    esac
done

mkdir -p -- "$out"
exec 9>"$out/.launch.lock"
flock -n 9 || { echo "Weld ablation is already running. See $out/run.log" >&2; exit 1; }
job=("$py" -B -u -m weld_ablation.run "${args[@]}")
if (( ! background )); then
    exec "${job[@]}"
fi
log="$out/run.log"
printf '\n%s  weld-ablation %s\n' "$(date -Is)" "${args[*]}" >>"$log"
nohup "${job[@]}" >>"$log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$out/run.pid"
printf 'PID %s    tail -f %q\n' "$pid" "$log"
