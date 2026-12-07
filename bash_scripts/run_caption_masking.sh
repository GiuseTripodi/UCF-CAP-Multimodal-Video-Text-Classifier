#!/bin/bash
# Label-leakage check: retrain the text encoder and the CLIP fusion head on captions with the
# crime-category words masked (scripts/mask_captions.py), for human and Qwen2.5-VL captions.
# Usage: VENV_PATH=/path/to/venv bash bash_scripts/run_caption_masking.sh
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VENV_PATH="${VENV_PATH:-}"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm
B=bash_scripts
S=data/UcfCap/splits
sub() { sbatch --parsable "$@"; }

[ -n "${VENV_PATH}" ] && source "${VENV_PATH}/bin/activate"
python3 scripts/mask_captions.py --save_dir data

Q=$S/generated_captions_Qwen2.5-VL-7B-Instruct.csv
T=$B/05b_train_text_cpu.sbatch.sh      # CPU: the group GPU quota is often full; DistilBERT is small
W="--num_workers 2"

# Controls: original captions retrained on the same CPU setup, so masked vs original differ only in the masking
TH=$(sub -J text_cpu_human $T --modality text --name text_distilbert_cpu_human --generated_captions $Q $W)
TG=$(sub -J text_cpu_gen $T --modality text --name text_distilbert_cpu_generated \
    --train_caption generated_caption --generated_captions $Q $W)
FC=$(sub -d afterok:$TH:$TG $B/06_train_fusion.sbatch.sh --name fusion_clip_cpu \
    --video_run video_clip_l14 --text_run text_distilbert_cpu_human --text_run_generated text_distilbert_cpu_generated)
echo "text_cpu_human=$TH text_cpu_generated=$TG fusion_clip_cpu=$FC"

for src in human generated; do
    TXT=$(sub -J mask_$src $T --modality text --name text_distilbert_masked_$src \
        --train_caption generated_caption --generated_captions $S/masked_${src}_captions.csv $W)
    # setting 'generated' of this fusion run = masked captions (train and test)
    FUS=$(sub -d afterok:$TXT:$TH $B/06_train_fusion.sbatch.sh --name fusion_clip_masked_$src \
        --video_run video_clip_l14 --text_run text_distilbert_cpu_human --text_run_generated text_distilbert_masked_$src)
    echo "text_distilbert_masked_$src=$TXT fusion_clip_masked_$src=$FUS"
done
