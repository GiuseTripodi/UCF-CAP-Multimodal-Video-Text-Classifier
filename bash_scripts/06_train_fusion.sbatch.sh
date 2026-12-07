#!/bin/bash --login
#SBATCH -p serial            # fusion heads are small MLPs, CPU is enough
#SBATCH -n 1
#SBATCH -t 0-4
#SBATCH -a 0-4               # one task per CV fold
#SBATCH -o logs/slurm/%x-%A_%a.out
#SBATCH -J fusion

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"
export OMP_NUM_THREADS=1

# Usage: sbatch 06_train_fusion.sbatch.sh [extra args for src/fusion/train_fusion.py]
python3 src/fusion/train_fusion.py --save_dir data --fold "${SLURM_ARRAY_TASK_ID}" "$@"
