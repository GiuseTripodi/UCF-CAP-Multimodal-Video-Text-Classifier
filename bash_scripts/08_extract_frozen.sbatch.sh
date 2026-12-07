#!/bin/bash --login
#SBATCH -p gpuA,gpuL         # A100 80GB or L40S 48GB, whichever frees first
#SBATCH -G 1
#SBATCH -n 8
#SBATCH -t 0-3
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -J frozen

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"

# Usage: sbatch 08_extract_frozen.sbatch.sh --backbone clip --model_path <path> --name video_clip_l14 [extra args]
python3 src/unimodal/extract_frozen.py --save_dir data "$@"
