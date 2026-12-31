#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mode=${1:-}
name=$mode
overrides=()
case "$mode" in
    sync|async|filtered) ;;
    separate)
        if grep -Fq '???' configs/separate.yaml; then
            echo "Заполните поля ??? в configs/separate.yaml." >&2
            exit 2
        fi
        k=${2:-1}
        case "$k" in
            1) warmup=1 ;;
            2) warmup=0.5 ;;
            4) warmup=0.25 ;;
            *) echo "Use a sync interval of 1, 2 or 4." >&2; exit 2 ;;
        esac
        # Each run has 12 updates of 8 prompts, with 8 extra prompts prefetched.
        name="separate_$k"
        overrides=(
            trainer.v1.separate_async.parameter_sync_step="$k"
            trainer.v1.separate_async.num_warmup_batches="$warmup"
            data.train_batch_size="$((8 * k))"
            trainer.total_training_steps="$((12 / k))"
        )
        ;;
    *) echo "Usage: bash scripts/run.sh {sync|async|filtered|separate [1|2|4]}" >&2; exit 2 ;;
esac

unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
compat=$PWD/.venv/usr/local/cuda-13.0/compat
if [[ -f $compat/libcuda.so.1 ]]; then
    export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export DATA_DIR="${DATA_DIR:-$PWD/data}"
export MODEL_PATH="${MODEL_PATH:-$DATA_DIR/Qwen2.5-0.5B-Instruct}"
export VERL_FILE_LOGGER_PATH="$PWD/artifacts/$name.jsonl"
# Concurrent Slurm jobs can receive the same local Ray job ID.
export VERL_IPC_JOB_ID="$UID-${SLURM_JOB_ID:-local}-$$"
export RAY_TMPDIR="/tmp/verl-$VERL_IPC_JOB_ID"
mkdir -p artifacts

python -m verl.trainer.main_ppo \
    --config-dir "$PWD/configs" --config-name "$mode" \
    trainer.experiment_name="$name" \
    ray_kwargs.ray_init.num_cpus="${SLURM_CPUS_PER_TASK:-null}" \
    "${overrides[@]}"
