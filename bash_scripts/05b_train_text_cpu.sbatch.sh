#!/bin/bash --login
#SBATCH -p multicore_small   # CPU: DistilBERT on ~1,250 short captions
#SBATCH -n 8
#SBATCH -t 0-8
#SBATCH -a 0-4               # one task per CV fold
#SBATCH -o logs/slurm/%x-%A_%a.out
#SBATCH -J text_cpu

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"

# Usage: sbatch 05_train_encoder.sbatch.sh --modality video --name video_timesformer [extra args]
export OMP_NUM_THREADS=8
python3 src/unimodal/train_encoder.py --save_dir data --fold "${SLURM_ARRAY_TASK_ID}" --num_workers 8 "$@"
