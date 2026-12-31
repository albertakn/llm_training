#!/usr/bin/env bash
#SBATCH --job-name=tp-sp-homework
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j.out

set -euo pipefail

# Submit from the homework directory; arguments specify the command to run.
cd "$SLURM_SUBMIT_DIR"
source .venv/bin/activate
export OMP_NUM_THREADS=1

if (( $# == 0 )); then
    set -- python -m pytest -q
fi

exec srun "$@"
