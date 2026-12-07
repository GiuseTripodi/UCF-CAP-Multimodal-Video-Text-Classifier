#!/bin/bash --login
#SBATCH -p multicore_small   # CPU fallback when the shared GPU quota is full
#SBATCH -n 4
#SBATCH -t 0-16
#SBATCH -a 0-39              # one task per shard of clips
#SBATCH -o logs/slurm/%x-%A_%a.out
#SBATCH -J frames_cpu

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"
export OMP_NUM_THREADS=4

# Usage: sbatch 08c_extract_frames_cpu.sbatch.sh --model_path <clip dir> [--name clip_frames_l14]
python3 src/unimodal/extract_frame_embeddings.py --save_dir data --threads 4 --num_workers 1 --chunk 32 \
    --shard ${SLURM_ARRAY_TASK_ID} --num_shards 40 "$@"
