# Shared setup for SLURM jobs. SLURM copies batch scripts to its spool dir, so the
# project root comes from PROJECT_ROOT (exported by run_all.sh) or the submit dir.
PROJECT_ROOT="${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${PROJECT_ROOT}" || exit 1

if command -v module >/dev/null 2>&1; then
    module load libs/cuda 2>/dev/null
fi

if [ -n "${VENV_PATH:-}" ] && [ -f "${VENV_PATH}/bin/activate" ]; then
    source "${VENV_PATH}/bin/activate"
elif [ -f "${PROJECT_ROOT}/.venv/bin/activate" ]; then
    source "${PROJECT_ROOT}/.venv/bin/activate"
fi

# Pretrained weights are expected in the HF cache; compute nodes may lack internet
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONUNBUFFERED=1
echo "Job ${SLURM_JOB_ID:-local} (array task ${SLURM_ARRAY_TASK_ID:-none}) on $(hostname), GPU(s): ${CUDA_VISIBLE_DEVICES:-none}"
