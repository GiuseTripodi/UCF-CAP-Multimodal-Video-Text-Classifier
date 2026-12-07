#!/bin/bash --login
#SBATCH -p serial            # small denoiser on precomputed features, CPU is enough
#SBATCH -n 1
#SBATCH -t 0-12
#SBATCH -o logs/slurm/%x-%A_%a.out
#SBATCH -J diffcap

source "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR}}/bash_scripts/_job_env.sh"
export OMP_NUM_THREADS=1

# Usage: sbatch [--export=ALL,DIFF_PART=<part>] -a <range> 11_diffusion_caption.sbatch.sh --encoder clip [args]
#   DIFF_PART=full   -a 0-4   generator on all training clips of fold <id>
#   DIFF_PART=inner  -a 0-24  cross-fit generator <id % 5> of fold <id / 5>
#   DIFF_PART=merge  -a 0-4   protocol B text run + generation quality, then protocol A
#   DIFF_PART=all    -a 0-4   everything sequentially (default)
ID="${SLURM_ARRAY_TASK_ID}"
PART="${DIFF_PART:-all}"
if [ "${PART}" = inner ]; then
    FOLD=$((ID / 5)); EXTRA="--inner_index $((ID % 5))"
else
    FOLD=${ID}; EXTRA=""
fi
python3 src/crossmodal/diffusion_caption.py --save_dir data --fold "${FOLD}" --part "${PART}" ${EXTRA} "$@" || exit 1

if [ "${PART}" = merge ] || [ "${PART}" = all ]; then
    ENCODER=$(echo "$@" | grep -oE -- '--encoder [a-z]+' | awk '{print $2}')
    python3 src/crossmodal/evaluate_generated.py --save_dir data --fold "${FOLD}" --encoder "${ENCODER:-clip}"
fi
