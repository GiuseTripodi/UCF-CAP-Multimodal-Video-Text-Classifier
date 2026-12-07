#!/bin/bash --login
#SBATCH -p gpuA              # A100 (80GB) GPUs
#SBATCH -G 1
#SBATCH -n 8
#SBATCH -t 0-3
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -J zeroshot

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"

# Usage: sbatch 07_zero_shot_vlm.sbatch.sh [extra args for scripts/zero_shot_vlm.py]
python3 scripts/zero_shot_vlm.py --save_dir data "$@"
