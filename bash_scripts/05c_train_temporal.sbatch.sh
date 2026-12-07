#!/bin/bash --login
#SBATCH -p multicore_small   # CPU: 2-layer transformer on frozen CLIP frame embeddings
#SBATCH -n 8
#SBATCH -t 0-8
#SBATCH -a 0-4               # one task per CV fold
#SBATCH -o logs/slurm/%x-%A_%a.out
#SBATCH -J temporal

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"
export OMP_NUM_THREADS=8

# Usage: sbatch 05c_train_temporal.sbatch.sh [extra args for src/unimodal/train_temporal.py]
python3 src/unimodal/train_temporal.py --save_dir data --fold "${SLURM_ARRAY_TASK_ID}" --threads 8 "$@"
