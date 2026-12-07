#!/bin/bash --login
#SBATCH -p gpuA              # A100 (80GB) GPUs
#SBATCH -G 1
#SBATCH -n 8
#SBATCH -t 0-6
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -J gen_captions

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"

# Usage: sbatch 04_generate_captions.sbatch.sh [extra args for scripts/generate_captions.py]
python3 scripts/generate_captions.py --save_dir data "$@"
