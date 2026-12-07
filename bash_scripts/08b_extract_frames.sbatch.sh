#!/bin/bash --login
#SBATCH -p gpuA,gpuL         # A100 80GB or L40S 48GB, whichever frees first
#SBATCH -G 1
#SBATCH -n 8
#SBATCH -t 0-4
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -J frames

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"

# Usage: sbatch 08b_extract_frames.sbatch.sh --model_path <clip dir> [--name clip_frames_l14]
python3 src/unimodal/extract_frame_embeddings.py --save_dir data "$@"
