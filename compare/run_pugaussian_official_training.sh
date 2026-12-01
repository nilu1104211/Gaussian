#!/usr/bin/env bash
# Original data scripts -> original train() loop -> original test() -> shared metrics.
set -euo pipefail

compare_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(dirname -- "$compare_dir")"
project_dir="$compare_dir/PU-Gaussian-main"
data_dir="$repo_dir/data/pugaussian_official_20261201"
fixed_test_root="$repo_dir/data/native_20261127_seed42"
run_dir=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --run-dir|--data-dir|--fixed-test-root)
            [[ $# -ge 2 ]] || { printf 'Missing value: %s\n' "$1" >&2; exit 2; }
            case "$1" in
                --run-dir) run_dir="$2" ;;
                --data-dir) data_dir="$2" ;;
                --fixed-test-root) fixed_test_root="$2" ;;
            esac
            shift 2 ;;
        -h|--help)
            printf 'Usage: bash compare/run_pugaussian_official_training.sh --run-dir NEW_DIRECTORY [--data-dir OFFICIAL_DATA] [--fixed-test-root FIXED_TESTS]\n'
            exit 0 ;;
        *) printf 'Unknown option: %s\n' "$1" >&2; exit 2 ;;
    esac
done

[[ -n "$run_dir" ]] || { printf '%s\n' '--run-dir is required' >&2; exit 2; }
cd -- "$repo_dir"
run_dir="$(realpath -m -- "$run_dir")"
data_dir="$(realpath -m -- "$data_dir")"
fixed_test_root="$(realpath -m -- "$fixed_test_root")"
[[ ! -e "$run_dir" ]] || { printf 'Existing run directory: %s\n' "$run_dir" >&2; exit 1; }
active_prefix="${CONDA_PREFIX:-}"
[[ "${active_prefix##*/}" == scdata-v3 ]] || { printf '%s\n' 'Run conda activate scdata-v3 first' >&2; exit 1; }
python="$active_prefix/bin/python"
[[ -x "$python" ]] || { printf 'Missing Python: %s\n' "$python" >&2; exit 1; }
export PYTHONPATH="$compare_dir/.pugaussian-runtime/python" PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=0 MPLBACKEND=Agg

mkdir -p -- "$run_dir"
stage=preflight
failure() {
    result=$?
    printf 'failed: %s, exit=%s\n' "$stage" "$result" > "$run_dir/status.txt"
    exit "$result"
}
trap failure ERR
printf '%s\n' preparing > "$run_dir/status.txt"

# Validate fixed tests before spending time generating training data.
"$python" -B - "$compare_dir" "$fixed_test_root" "$run_dir" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from prepare_native_data import test_files
from retrain_common import write_json, sha256
root, run = map(Path, sys.argv[2:])
tests = {name: test_files(root / folder / 'test', count)
         for name, folder, count in [('pu1k', 'PU1K', 127), ('pugan', 'PU-GAN', 27)]}
files = ['prepare_pugaussian_official_data.py', 'run_pugaussian_official_training.sh',
         'evaluate_pugaussian_protocol.py', 'PU-Gaussian-main/train.py',
         'PU-Gaussian-main/test.py', 'PU-Gaussian-main/data.py',
         'PU-Gaussian-main/configs.py', 'PU-Gaussian-main/model/models.py']
write_json(run / 'protocol.json', dict(
    pipeline='official_data_scripts_and_official_top_level_train_loop',
    epochs=200, stage1_epochs=100, gaussian_samples=dict(stage1=20, stage2=6, inference=6),
    batch_size=32, seed=42, training_split='upstream train_test_split(test_size=0.1)',
    inference_randomness='Upstream test.py; no per-shape seed injection',
    checkpoint_selection='fixed_epoch_200; upstream filename uses zero-based epoch_199',
    HD_convention='bidirectional_max_squared_sum_v1', fixed_test_root=str(root),
    test_sha256=tests, sources={p: sha256(Path(sys.argv[1]) / p) for p in files}))
print('Verified both fixed test sets', flush=True)
PY

stage=official_data
if [[ -f "$data_dir/official_data_manifest.json" ]]; then
    "$python" -B -u "$compare_dir/prepare_pugaussian_official_data.py" --output-root "$data_dir" --resume
else
    "$python" -B -u "$compare_dir/prepare_pugaussian_official_data.py" --output-root "$data_dir"
fi

# Data preparation releases this same lock before the official training starts.
exec 9> "$compare_dir/.pugaussian-runtime/training.lock"
flock -n 9 || { printf '%s\n' 'Another training queue is running' >&2; exit 1; }

for dataset in pugan pu1k; do
    folder=PU-GAN
    [[ "$dataset" == pu1k ]] && folder=PU1K
    model_dir="$run_dir/$dataset"
    mkdir -p -- "$model_dir/checkpoints"
    stage="${dataset}_training"
    printf 'running: %s\n' "$stage" > "$run_dir/status.txt"
    printf 'OFFICIAL TRAIN: %s; 100+100 epochs; batch 32; samples 20 -> 6\n' "$dataset"
    (
        cd -- "$project_dir"
        "$python" -B -u train.py --dataset "$dataset" --max_epochs 200 --stage_1_max_epochs 100 \
            --training_stage 1 --num_samples 20 --batch_size 32 --random_seed 42 \
            --lr_init 0.001 --decay_iter 50000 --distribution gaussian \
            --pugan_path "$data_dir/PU-GAN/train/pugan_x20.h5" \
            --pu1k_path "$data_dir/PU1K/train/pu1k_x20.h5" \
            --model_dir "$model_dir/checkpoints" --tensorboard_dir "$model_dir/tensorboard"
    ) > "$model_dir/train.log" 2>&1

    checkpoint="$("$python" -B - "$model_dir/checkpoints" "$fixed_test_root/$folder/test" "$run_dir/protocol.json" "$dataset" "$compare_dir" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[5])
from prepare_native_data import test_files
from retrain_common import read_json
expected = read_json(sys.argv[3])['test_sha256'][sys.argv[4]]
if test_files(Path(sys.argv[2]), 127 if sys.argv[4] == 'pu1k' else 27) != expected:
    raise SystemExit('Fixed test files changed during training')
files = list(Path(sys.argv[1]).glob('PU_Gaussian_epoch_199_*_refined.pth'))
if len(files) != 1:
    raise SystemExit(f'Expected one final epoch checkpoint, found {len(files)}')
print(files[0])
PY
)"
    printf '%s\n' "$checkpoint" > "$model_dir/final_checkpoint.txt"
    stage="${dataset}_inference"
    printf 'running: %s\n' "$stage" > "$run_dir/status.txt"
    (
        cd -- "$project_dir"
        "$python" -B -u test.py --dataset "$dataset" --r 4 --up_rate 4 --num_samples 6 \
            --num_points 256 --patch_rate 3 --ckpt "$checkpoint" \
            --test_input_path "$fixed_test_root/$folder/test/input_2048" \
            --test_gt_path "$fixed_test_root/$folder/test/gt_8192" --save_dir "$model_dir/test"
    ) > "$model_dir/test.log" 2>&1
    stage="${dataset}_evaluation"
    printf 'running: %s\n' "$stage" > "$run_dir/status.txt"
    "$python" -B -u "$compare_dir/evaluate_pugaussian_protocol.py" --dataset "$folder" \
        --input-dir "$fixed_test_root/$folder/test/input_2048" \
        --gt-dir "$fixed_test_root/$folder/test/gt_8192" --mesh-dir "$fixed_test_root/$folder/test/meshes" \
        --prediction "PU-Gaussian-official-trained=$model_dir/test/xyz" --output-dir "$model_dir/test/metrics"
done

"$python" -B - "$run_dir" "$compare_dir" <<'PY'
import csv
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[2])
from retrain_common import write_json, sha256
run = Path(sys.argv[1])
rows, checkpoints = [], {}
for dataset in ('pugan', 'pu1k'):
    with (run / dataset / 'test/metrics/summary.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows.extend(dict(row, epoch=200, selection='fixed_final_epoch_no_test_selection')
                    for row in csv.DictReader(stream))
    checkpoint = Path((run / dataset / 'final_checkpoint.txt').read_text().strip())
    checkpoints[dataset] = dict(path=str(checkpoint), sha256=sha256(checkpoint))
with (run / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
write_json(run / 'completed.json', dict(status='completed', checkpoints=checkpoints))
PY
printf '%s\n' completed > "$run_dir/status.txt"
printf 'COMPLETED: %s\n' "$run_dir/summary.csv"
