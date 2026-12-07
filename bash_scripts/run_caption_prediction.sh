#!/bin/bash
# Fourth round: cross-modal caption prediction (predict the human-caption embedding from video).
# Needs video_clip_l14 features (run_improvements.sh).
# Usage: MODELS=/dir/with/local/weights VENV_PATH=/path/to/venv bash bash_scripts/run_caption_prediction.sh
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VENV_PATH="${VENV_PATH:-}"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm

M="${MODELS:?set MODELS to the directory holding the downloaded weights}"
B=bash_scripts
sub() { sbatch --parsable --export=ALL "$@"; }
fuse() { sub -d afterok:$1 $B/06_train_fusion.sbatch.sh --name $2 --video_run video_clip_l14 --text_run $3; }

# Frozen text embeddings of the human captions (regression targets)
E=$(sub $B/10_embed_captions.sbatch.sh "$M")
echo "embed_captions=$E"

for enc in clip mpnet; do
    P=$(sub -J cappred_$enc -d afterok:$E $B/09_caption_prediction.sbatch.sh --encoder $enc)
    echo "caption_pred_$enc=$P"
    echo "fusion_clip_predcap_$enc=$(fuse $P fusion_clip_predcap_$enc caption_pred_$enc)"
    echo "fusion_clip_truecap_$enc=$(fuse $P fusion_clip_truecap_$enc caption_true_$enc)"
    [ $enc = clip ] && echo "fusion_clip_videocopy=$(fuse $P fusion_clip_videocopy control_videocopy)"
done
