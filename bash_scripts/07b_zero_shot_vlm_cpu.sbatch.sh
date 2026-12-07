#!/bin/bash --login
#SBATCH -p multicore_small   # CPU fallback when the shared GPU quota is full
#SBATCH -n 8
#SBATCH -t 0-24
#SBATCH -a 0-19              # one task per shard of clips
#SBATCH -o logs/slurm/%x-%A_%a.out
#SBATCH -J vlm_cpu

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"
export OMP_NUM_THREADS=8

# Usage: sbatch 07b_zero_shot_vlm_cpu.sbatch.sh [args for scripts/zero_shot_vlm.py]; then run it with --merge
python3 scripts/zero_shot_vlm.py --save_dir data --device cpu --threads 8 --batch_size 2 \
    --shard ${SLURM_ARRAY_TASK_ID} --num_shards 20 "$@"
