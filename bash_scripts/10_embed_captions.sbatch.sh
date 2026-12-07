#!/bin/bash --login
#SBATCH -p serial
#SBATCH -n 1
#SBATCH -t 0-2
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -J embed_caps

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"

# Usage: sbatch 10_embed_captions.sbatch.sh <dir with clip-vit-large-patch14 and all-mpnet-base-v2>
M="$1"
python3 src/crossmodal/embed_captions.py --save_dir data --encoder clip --model_path "$M/clip-vit-large-patch14"
python3 src/crossmodal/embed_captions.py --save_dir data --encoder mpnet --model_path "$M/all-mpnet-base-v2"
