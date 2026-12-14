#!/usr/bin/env bash
# Run from any directory. Repeating the same command resumes this independent queue.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
cd "$repo"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
processed="${DATA_ROOT:-/home/zk/fluid_resampling}/processed"
runs="$repo/compare/phys-liquid-runs"
out="${FLUID9_OUT:-$runs/fluid9-directions}"
folder="$out"
extra=()
background=0
for flag in "$@"; do
    case "$flag" in
        --background) background=1 ;;
        --smoke) extra=(--smoke); folder="$out/smoke" ;;
        *) echo "Usage: bash $0 [--background] [--smoke]" >&2; exit 2 ;;
    esac
done
[[ -x "$py" ]] || { echo "Python not found: $py" >&2; exit 1; }
command -v flock >/dev/null || { echo "Linux flock is required" >&2; exit 1; }
for file in "$here"/fluid9_{direction,train,validate,evaluate,queue}.py \
            "$here"/fluid8_l3_{train,validate,evaluate}.py \
            "$processed/training_patches_256_1024_v1"/{manifest.json,train.h5,val.h5} \
            "$processed"/{train,val}_full_boundary_2048_8192_v1/sample_manifest.csv; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
if [[ "$folder" == "$out" && ! -r "$processed/test_full_boundary_2048_8192_v1/sample_manifest.csv" ]]; then
    echo "Missing test manifest in $processed" >&2
    exit 1
fi
mkdir -p "$runs" "$folder"
log="$folder/queue.log"
export PYTHONPATH="$repo/compare/.pugaussian-runtime/python:$repo/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Keep this nonblocking guard in the detached process. Also serialize with the earlier GPU queue.
exec 9>>"$folder/launcher.lock"
flock -n 9 || { echo "G1/G2 queue already running. Log: $log"; exit 0; }
cmd=(flock "$runs/gradpu_l3.lock" "$py" -B -u "$here/fluid9_queue.py" --processed "$processed" --output "$out" "${extra[@]}")
if (( background )); then
    echo "[$(date -Is)] Waiting for GPU queue lock | G1 train -> validate -> test -> G2 train -> validate -> test" >>"$log"
    nohup "${cmd[@]}" >>"$log" 2>&1 </dev/null &
    echo "G1/G2 queue PID $! | log: $log"
    echo "tail -n 30 -f \"$log\""
else
    "${cmd[@]}" 2>&1 | tee -a "$log"
fi
