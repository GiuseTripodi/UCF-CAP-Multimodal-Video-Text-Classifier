#!/bin/bash
# Third round (run after run_improvements.sh):
#   * re-run the fusion heads used in the paper so they also save per-clip predictions
#     (needed by scripts/significance.py)
#   * text-encoder ablation: RoBERTa, DeBERTa-v3, MPNet, fused with frozen CLIP video features
# Usage: MODELS=/dir/with/local/weights VENV_PATH=/path/to/venv bash bash_scripts/run_paper_extras.sh
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VENV_PATH="${VENV_PATH:-}"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm

M="${MODELS:?set MODELS to the directory holding the downloaded weights}"
B=bash_scripts
CAPS=data/UcfCap/splits/generated_captions_Qwen2.5-VL-7B-Instruct.csv
sub() { sbatch --parsable --export=ALL "$@"; }

# Fusion re-runs (same arguments as before, now also writing preds_<setting>_<head>.csv)
for video in timesformer videomae siglip clip_l14; do
    name=$([ $video = timesformer ] && echo fusion || echo fusion_$video)
    echo "$name=$(sub $B/06_train_fusion.sbatch.sh --name $name --video_run video_$video \
        --text_run text_distilbert_human --text_run_generated text_distilbert_generated)"
done
for size in 7B 32B; do
    echo "fusion_captions_${size}v2=$(sub $B/06_train_fusion.sbatch.sh --name fusion_captions_${size}v2 \
        --video_run video_timesformer --text_run text_distilbert_human_${size}v2 \
        --text_run_generated text_distilbert_generated_${size}v2)"
done

# Text-encoder ablation
declare -A POOLING=([roberta-base]=cls [deberta-v3-base]=cls [all-mpnet-base-v2]=mean)
for enc in roberta-base deberta-v3-base all-mpnet-base-v2; do
    common="--modality text --model_name $M/$enc --text_pooling ${POOLING[$enc]} --generated_captions $CAPS"
    TH=$(sub -J th_$enc -t 0-1 $B/05_train_encoder.sbatch.sh $common --name text_${enc}_human)
    TG=$(sub -J tg_$enc -t 0-1 $B/05_train_encoder.sbatch.sh $common --name text_${enc}_generated \
        --train_caption generated_caption)
    FU=$(sub -d afterok:$TH:$TG $B/06_train_fusion.sbatch.sh --name fusion_clip_$enc --video_run video_clip_l14 \
        --text_run text_${enc}_human --text_run_generated text_${enc}_generated)
    echo "text_${enc}_human=$TH text_${enc}_generated=$TG fusion_clip_$enc=$FU"
done
