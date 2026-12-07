#!/bin/bash
# Second round of experiments (run after run_all.sh):
#   (1) frozen video backbones: CLIP ViT-L/14, SigLIP, VideoMAE
#   (2) more frames + test-time crop averaging: TimeSformer 32 frames x 3 crops
#   (3) anomaly-focused captions (prompt v2) from Qwen2.5-VL 7B and 32B
# Each video variant is fused with the v1 captions, and each caption variant with
# the original TimeSformer, so the two effects can be read separately.
# Usage: MODELS=/dir/with/local/weights VENV_PATH=/path/to/venv bash bash_scripts/run_improvements.sh
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VENV_PATH="${VENV_PATH:-}"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm

M="${MODELS:?set MODELS to the directory holding the downloaded weights}"
B=bash_scripts
SPLITS=data/UcfCap/splits
sub() { sbatch --parsable --export=ALL "$@"; }

# (1) + (2) video variants
declare -A VIDEO_JOB
VIDEO_JOB[video_clip_l14]=$(sub -J clip $B/08_extract_frozen.sbatch.sh \
    --backbone clip --model_path $M/clip-vit-large-patch14 --name video_clip_l14 --num_frames 32)
VIDEO_JOB[video_siglip]=$(sub -J siglip $B/08_extract_frozen.sbatch.sh \
    --backbone siglip --model_path $M/siglip-so400m-patch14-384 --name video_siglip --num_frames 32 --batch_size 4)
VIDEO_JOB[video_videomae]=$(sub -J videomae $B/08_extract_frozen.sbatch.sh \
    --backbone videomae --model_path $M/videomae-base-finetuned-kinetics --name video_videomae --num_frames 16 --test_clips 3)
VIDEO_JOB[video_timesformer_f32_tc3]=$(sub -J tsf32 $B/05_train_encoder.sbatch.sh \
    --modality video --name video_timesformer_f32_tc3 --num_frames 32 --test_clips 3)

for run in "${!VIDEO_JOB[@]}"; do
    FU=$(sub -d afterok:${VIDEO_JOB[$run]} $B/06_train_fusion.sbatch.sh --name fusion_${run#video_} \
        --video_run $run --text_run text_distilbert_human --text_run_generated text_distilbert_generated)
    echo "$run=${VIDEO_JOB[$run]} fusion_${run#video_}=$FU"
done

# (3) caption variants
for size in 7B 32B; do
    batch=$([ $size = 32B ] && echo 4 || echo 8)
    CAP=$(sub -J cap${size}v2 -t 0-12 $B/04_generate_captions.sbatch.sh \
        --model_name $M/Qwen2.5-VL-${size}-Instruct --prompt v2 --batch_size $batch)
    CSV=${SPLITS}/generated_captions_Qwen2.5-VL-${size}-Instruct_v2.csv
    TH=$(sub -J txt_h${size} -t 0-1 -d afterok:$CAP $B/05_train_encoder.sbatch.sh \
        --modality text --name text_distilbert_human_${size}v2 --generated_captions $CSV)
    TG=$(sub -J txt_g${size} -t 0-1 -d afterok:$CAP $B/05_train_encoder.sbatch.sh \
        --modality text --name text_distilbert_generated_${size}v2 --train_caption generated_caption --generated_captions $CSV)
    FU=$(sub -d afterok:$TH:$TG $B/06_train_fusion.sbatch.sh --name fusion_captions_${size}v2 \
        --video_run video_timesformer --text_run text_distilbert_human_${size}v2 \
        --text_run_generated text_distilbert_generated_${size}v2)
    echo "captions_${size}v2=$CAP text_h=$TH text_g=$TG fusion=$FU"
done

echo "When done: python3 scripts/aggregate_results.py --save_dir data"
