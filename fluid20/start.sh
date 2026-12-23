#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
if [[ ! -f "$py" || ! -x "$py" ]]; then
    printf 'Cannot execute %s. Set PYTHON_BIN to the full scdata-v3 Python path.\n' "$py" >&2
    exit 1
fi
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

out=compare/phys-liquid-runs/fluid20-v1
background=0
args=()
while (( $# )); do
    case "$1" in
        --background) background=1 ;;
        -h|--help) exec "$py" -B -u -m fluid20.finetune --help ;;
        --out|--out=*)
            if [[ "$1" == --out ]]; then
                args+=("$1")
                shift
                out="${1:-}"
            else
                out="${1#--out=}"
            fi
            if [[ -z "$out" || "$out" == --* ]]; then
                echo 'Provide a directory after --out.' >&2
                exit 2
            fi
            args+=("$1")
            ;;
        *) args+=("$1") ;;
    esac
    shift
done

command -v flock >/dev/null || { echo 'flock (util-linux) is required.' >&2; exit 1; }
mkdir -p -- "$out"
# Python inherits this open descriptor through exec or nohup. A stale PID never blocks a restart.
exec 9>"$out/.run.lock"
if ! flock -n 9; then
    printf 'Cannot lock %s. Check for a running Fluid20 job in this directory.\n' "$out" >&2
    exit 1
fi
if (( ! background )); then
    exec "$py" -B -u -m fluid20.finetune "${args[@]}"
fi

command -v nohup >/dev/null || { echo 'nohup is required for --background.' >&2; exit 1; }
log="$out/run.log"
printf '\n%s  fluid20 %s\n' "$(date -Is)" "${args[*]}" >>"$log"
nohup "$py" -B -u -m fluid20.finetune "${args[@]}" >>"$log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$out/run.pid"
printf 'PID %s    tail -f %q\n' "$pid" "$log"
