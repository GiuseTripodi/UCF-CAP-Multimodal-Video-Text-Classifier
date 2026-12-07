#!/bin/bash
# Fifth round: diffusion-generated caption embeddings (PhenoSeq-style), both protocols.
# Needs video_clip_l14 features, the frozen caption embeddings and the regression predictor runs
# (run_caption_prediction.sh). Generators train as parallel single-core jobs.
# Usage: VENV_PATH=/path/to/venv bash bash_scripts/run_diffusion_caption.sh [extra args for diffusion_caption.py]
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VENV_PATH="${VENV_PATH:-}"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm

B=bash_scripts
sub() { sbatch --parsable "$@"; }

for enc in clip mpnet; do
    FULL=$(sub --export=ALL,DIFF_PART=full -a 0-4 -J diff_full_$enc $B/11_diffusion_caption.sbatch.sh --encoder $enc "$@")
    INNER=$(sub --export=ALL,DIFF_PART=inner -a 0-24 -J diff_inner_$enc $B/11_diffusion_caption.sbatch.sh --encoder $enc "$@")
    MERGE=$(sub --export=ALL,DIFF_PART=merge -a 0-4 -t 0-4 -J diff_merge_$enc -d afterok:$FULL:$INNER \
        $B/11_diffusion_caption.sbatch.sh --encoder $enc "$@")
    # Protocol B: fusion head trained and tested on generated (cross-fitted) embeddings
    FUSE=$(sub --export=ALL -d afterok:$MERGE $B/06_train_fusion.sbatch.sh --name fusion_clip_diffcap_$enc \
        --video_run video_clip_l14 --text_run caption_diff_$enc)
    echo "diff_full_$enc=$FULL diff_inner_$enc=$INNER diff_merge_$enc=$MERGE fusion_clip_diffcap_$enc=$FUSE"
done
