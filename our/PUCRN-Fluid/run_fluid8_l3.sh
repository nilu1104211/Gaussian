#!/usr/bin/env bash
# bash our/PUCRN-Fluid/run_fluid8_l3.sh [--background] [--smoke]
# Fixed v1 architecture, original L3 loss. Reuse the same command to resume.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
cd "$repo"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
processed="${DATA_ROOT:-/home/zk/fluid_resampling}/processed"
out="${FLUID8_L3_OUT:-$repo/compare/phys-liquid-runs/fluid8-l3-scratch}"
workers="${VAL_WORKERS:-2}"
background=0
extra=()
for flag in "$@"; do
    case "$flag" in
        --background) background=1 ;;
        --smoke) extra=(--smoke) ;;
        *) echo "Usage: bash $0 [--background] [--smoke]" >&2; exit 2 ;;
    esac
done
[[ "$workers" =~ ^[1-9][0-9]*$ ]] || { echo "VAL_WORKERS must be positive" >&2; exit 2; }
[[ -x "$py" ]] || { echo "Missing Python: $py" >&2; exit 1; }
for file in "$here"/fluid8_l3_{train,validate}.py \
            "$processed/training_patches_256_1024_v1"/{manifest.json,train.h5,val.h5} \
            "$processed"/{train,val}_full_boundary_2048_8192_v1/sample_manifest.csv; do
    [[ -r "$file" ]] || { echo "Missing input: $file" >&2; exit 1; }
done
folder="$out"
if (( ${#extra[@]} )); then folder="$out/smoke"; fi
mkdir -p "$folder"
if (( background )); then
    nohup bash "$here/run_fluid8_l3.sh" "${extra[@]}" >> "$folder/train.log" 2>&1 < /dev/null &
    echo "L3 scratch | PID $! | log: $folder/train.log"
    echo "tail -f \"$folder/train.log\""
    exit 0
fi
# The Linux queue lock spans both processes. Each Python stage also has its own lock.
if command -v flock >/dev/null; then
    exec 9>>"$folder/queue.lock"
    flock -n 9 || { echo "L3 queue already running in $folder" >&2; exit 1; }
fi
export PYTHONPATH="$repo/compare/.pugaussian-runtime/python:$repo/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
echo "[$(date -Is)] Original L3 | v1 random initialization | output=$folder"
df -h "$folder"
"$py" -B -c 'import h5py, numpy, open3d, scipy, torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable")
print("GPU:", torch.cuda.get_device_name(0), "PyTorch:", torch.__version__)'
args=(--processed "$processed" --output "$out" "${extra[@]}")
echo "[$(date -Is)] Training or resuming L3"
"$py" -B -u "$here/fluid8_l3_train.py" "${args[@]}"
echo "[$(date -Is)] Validating L3 with archived controls on the validation split"
"$py" -B -u "$here/fluid8_l3_validate.py" "${args[@]}" --workers "$workers"
echo "[$(date -Is)] L3 scratch completed"
