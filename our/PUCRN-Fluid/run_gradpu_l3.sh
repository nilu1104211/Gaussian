#!/usr/bin/env bash
# One resumable GPU queue. Also works if the previous Grad-PU/L3 queue is still active.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
cd "$repo"
runs="$repo/compare/phys-liquid-runs"
g="${GRADPU_STEP153_OUT:-$runs/gradpu-fluid6-step153}"
l="${FLUID8_L3_OUT:-$runs/fluid8-l3-scratch}"
py="${PYTHON_BIN:-/home/zk/anaconda3/envs/scdata-v3/bin/python}"
processed="${DATA_ROOT:-/home/zk/fluid_resampling}/processed"
validation="$l/validation-10-20-30-40-50-60-70-80-90-100"
log="$runs/gradpu_l3_test.log"
command -v flock >/dev/null || { echo "Linux flock required" >&2; exit 1; }
[[ -x "$py" ]] || { echo "Missing Python: $py" >&2; exit 1; }
mkdir -p "$runs" "$g" "$l"
if [[ $# == 1 && "$1" == --background ]]; then
    nohup bash "$here/run_gradpu_l3.sh" >> "$log" 2>&1 < /dev/null &
    echo "Grad-PU + L3 | PID $! | tail -n 30 -f \"$log\""
    exit 0
fi
[[ $# == 0 ]] || { echo "Usage: bash $0 [--background]" >&2; exit 2; }
exec 7>>"$runs/gradpu_l3_test.lock"
flock -n 7 || { echo "This queue is already running"; exit 0; }
trap 'echo "Queue stopped at line $LINENO. Check the log and repeat the same command to resume." >&2' ERR

# The old inline queue owns fd 8 until both scripts return. Do not preempt it.
echo "[$(date -Is)] Waiting for any active Grad-PU or L3 work"
exec 8>>"$runs/gradpu_l3.lock"
flock 8
flock "$g/pipeline.lock" true
flock "$l/queue.lock" true

export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
complete() {
    [[ -s "$1" ]] && "$py" -B -c '
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    obj = json.load(f)
sys.exit(0 if obj["state"] == "completed" and not obj["diagnostic"] else 1)
' "$1"
}

if ! complete "$g/status.json" || [[ ! -s "$g/test/metrics/summary.csv" ]]; then
    echo "[$(date -Is)] Running or resuming Grad-PU validation and test"
    bash compare/phys_liquid/run_gradpu_step153.sh 2>&1 | tee -a "$g/run.log"
fi
echo "[$(date -Is)] Grad-PU completed"
if ! complete "$l/L3/status.json" || ! complete "$validation/status.json" || [[ ! -s "$validation/selection.json" ]]; then
    echo "[$(date -Is)] Running or resuming L3 training and validation"
    bash "$here/run_fluid8_l3.sh" 2>&1 | tee -a "$l/train.log"
fi
echo "[$(date -Is)] L3 training and validation completed"
if ! complete "$l/test/status.json" || [[ ! -s "$l/test/metrics/summary.csv" ]]; then
    export PYTHONPATH="$repo/compare/.pugaussian-runtime/python:$repo/compare/.physliquid-runtime/python${PYTHONPATH:+:$PYTHONPATH}"
    echo "[$(date -Is)] Running or resuming L3 test"
    "$py" -B -u "$here/fluid8_l3_evaluate.py" --output "$l" --processed "$processed" \
        --workers "${METRIC_WORKERS:-4}" 2>&1 | tee -a "$l/test.log"
fi
echo "[$(date -Is)] Completed both tests"
cat "$g/test/metrics/summary.csv"
cat "$l/test/metrics/summary.csv"
