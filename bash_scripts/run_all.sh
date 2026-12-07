#!/bin/bash
# Submit the full CV pipeline with SLURM dependencies:
#   splits -> captions -> {video, text(human), text(generated)} encoders -> fusion
# Usage: VENV_PATH=/path/to/venv bash bash_scripts/run_all.sh
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VENV_PATH="${VENV_PATH:-}"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm

[ -n "${VENV_PATH}" ] && source "${VENV_PATH}/bin/activate"
python3 scripts/make_splits.py --save_dir data

# Local copy or HF id of the captioner; the CSV name follows the last path component
CAPTION_MODEL="${CAPTION_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
CAPTIONS=data/UcfCap/splits/generated_captions_$(basename "${CAPTION_MODEL}").csv
B=bash_scripts
sub() { sbatch --parsable --export=ALL "$@"; }

CAP=$(sub $B/04_generate_captions.sbatch.sh --model_name "${CAPTION_MODEL}")
VID=$(sub -J video $B/05_train_encoder.sbatch.sh --modality video --name video_timesformer)
TXT_H=$(sub -J text_h -t 0-1 -d afterok:$CAP $B/05_train_encoder.sbatch.sh \
    --modality text --name text_distilbert_human --generated_captions $CAPTIONS)
TXT_G=$(sub -J text_g -t 0-1 -d afterok:$CAP $B/05_train_encoder.sbatch.sh \
    --modality text --name text_distilbert_generated --train_caption generated_caption --generated_captions $CAPTIONS)
FUS=$(sub -d afterok:$VID:$TXT_H:$TXT_G $B/06_train_fusion.sbatch.sh \
    --video_run video_timesformer --text_run text_distilbert_human --text_run_generated text_distilbert_generated)

echo "Submitted: captions=$CAP video=$VID text_human=$TXT_H text_generated=$TXT_G fusion=$FUS"
echo "When done: python3 scripts/aggregate_results.py --save_dir data"
