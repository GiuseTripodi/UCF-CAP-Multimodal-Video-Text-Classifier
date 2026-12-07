#!/bin/bash
# Temporal variants of the CLIP video embedding, run after the dense frame extraction:
#   08b_extract_frames.sbatch.sh  -> data/runs/clip_frames_l14/frames.npz (every frame, frozen CLIP)
#   video_clip_dense32 / _all / _all_motion  (fixed vectors, scripts/build_temporal_variants.py)
#   video_clip_temporal                      (temporal transformer, src/unimodal/train_temporal.py)
# Each is fused with the DistilBERT caption runs, as fusion_clip_l14.
# Usage: EXTRACT_JOB=<job id or empty> VENV_PATH=/path/to/venv bash bash_scripts/run_temporal.sh
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export VENV_PATH="${VENV_PATH:-}"
cd "${PROJECT_ROOT}"
mkdir -p logs/slurm
B=bash_scripts
sub() { sbatch --parsable --export=ALL "$@"; }
DEP=${EXTRACT_JOB:+-d afterok:$EXTRACT_JOB}

# Fixed-vector variants: cheap, single CPU job
cat > logs/slurm/build_variants.sh <<EOS
#!/bin/bash --login
#SBATCH -p serial
#SBATCH -n 1
#SBATCH -t 0-2
#SBATCH -o logs/slurm/%x-%j.out
#SBATCH -J variants
source "\${PROJECT_ROOT}/bash_scripts/_job_env.sh"
python3 scripts/build_temporal_variants.py --save_dir data
EOS
VAR=$(sub $DEP logs/slurm/build_variants.sh)
TMP=$(sub $DEP $B/05c_train_temporal.sbatch.sh)
echo "variants=$VAR temporal=$TMP"

for run in clip_dense32 clip_all clip_all_motion clip_temporal; do
    dep=$([ $run = clip_temporal ] && echo $TMP || echo $VAR)
    FU=$(sub -d afterok:$dep $B/06_train_fusion.sbatch.sh --name fusion_${run} \
        --video_run video_${run} --text_run text_distilbert_human --text_run_generated text_distilbert_generated)
    echo "fusion_${run}=$FU"
done
echo "When done: python3 scripts/aggregate_results.py --save_dir data && python3 scripts/significance.py --families significance_temporal"
