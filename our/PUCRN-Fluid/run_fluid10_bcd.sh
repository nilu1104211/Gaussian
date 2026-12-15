#!/usr/bin/env bash
# Linux launcher. Use the selected Python environment without the old PU overlays.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
cd "$repo"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
processed="${DATA_ROOT:-/home/zk/fluid_resampling}/processed"
runs="$repo/compare/phys-liquid-runs"
out="${FLUID10_OUT:-$runs/fluid10-bcd}"
folder="$out"
epochs=100
group=all
stage=all
background=0
check_env=0
extra=()
usage() {
    echo "       bash $0 --check-env"
    echo "Usage: bash $0 [--epochs 10|20|...|100] [--group all|B|C|D] [--stage all|train|train-val|validate|test] [--smoke] [--background]"
}
while (( $# )); do
    case "$1" in
        --check-env) check_env=1 ;;
        --background) background=1 ;;
        --smoke) extra=(--smoke); folder="$out/smoke" ;;
        --group|--stage|--epochs)
            (( $# >= 2 )) || { usage >&2; exit 2; }
            case "$1" in
                --group) group="$2" ;;
                --stage) stage="$2" ;;
                --epochs) epochs="$2" ;;
            esac
            shift ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
    shift
done
[[ "$epochs" =~ ^([1-9]0|100)$ && "$group" =~ ^(all|B|C|D)$ && "$stage" =~ ^(all|train|train-val|validate|test)$ ]] || { usage >&2; exit 2; }
[[ "${FLUID10_DETERMINISTIC:-0}" =~ ^[01]$ ]] || { echo "Expected FLUID10_DETERMINISTIC=0 or 1" >&2; exit 2; }
[[ -x "$py" ]] || { echo "Python not found: $py" >&2; exit 1; }
unset PYTHONPATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if (( check_env )); then
    exec "$py" -B -u "$here/fluid10_check_env.py"
fi
command -v flock >/dev/null || { echo "Linux flock is required" >&2; exit 1; }
for file in "$here"/fluid10_{direction,geometry,objective,train,validate,evaluate,queue}.py \
            "$here"/fluid9_{direction,validate,evaluate,queue}.py \
            "$processed/training_patches_256_1024_v1"/{manifest.json,train.h5,val.h5} \
            "$processed"/{train,val}_full_boundary_2048_8192_v1/sample_manifest.csv; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
if [[ "$folder" == "$out" && ( "$stage" == all || "$stage" == test ) && ! -r "$processed/test_full_boundary_2048_8192_v1/sample_manifest.csv" ]]; then
    echo "Missing test manifest in $processed" >&2
    exit 1
fi
mkdir -p "$runs" "$folder"
log="$folder/queue.log"
exec 9>>"$folder/launcher.lock"
flock -n 9 || { echo "Fluid10 already running. No second job queued. Log: $log"; exit 0; }
cmd=(flock "$runs/gradpu_l3.lock" "$py" -B -u "$here/fluid10_queue.py"
     --processed "$processed" --output "$out" --group "$group" --stage "$stage" --epochs "$epochs" "${extra[@]}")
if (( background )); then
    echo "[$(date -Is)] Waiting for GPU queue lock | group=$group | stage=$stage | epochs=$epochs ${extra[*]}" >>"$log"
    nohup "${cmd[@]}" >>"$log" 2>&1 </dev/null &
    echo "Fluid10 queue PID $! | log: $log"
    echo "tail -n 30 -f \"$log\""
else
    "${cmd[@]}" 2>&1 | tee -a "$log"
fi
