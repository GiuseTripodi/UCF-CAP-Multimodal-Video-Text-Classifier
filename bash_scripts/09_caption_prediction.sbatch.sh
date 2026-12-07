#!/bin/bash --login
#SBATCH -p serial            # small MLPs on precomputed features, CPU is enough
#SBATCH -n 1
#SBATCH -t 0-4
#SBATCH -a 0-4               # one task per CV fold
#SBATCH -o logs/slurm/%x-%A_%a.out
#SBATCH -J cappred

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"
export OMP_NUM_THREADS=1

# Usage: sbatch 09_caption_prediction.sbatch.sh --encoder clip [extra args]
python3 src/crossmodal/predict_caption_embedding.py --save_dir data --fold "${SLURM_ARRAY_TASK_ID}" "$@"
