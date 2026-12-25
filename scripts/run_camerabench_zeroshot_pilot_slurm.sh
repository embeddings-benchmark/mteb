#!/bin/bash
# Pilot for the four CameraBench zero-shot tasks: 2 models x 4 tasks = 8 array elements.
# Results go to results_camerabench_zeroshot_pilot/ (override: ZS_OUTDIR), NOT the usual results folder.
# Element index = MODEL_INDEX * 4 + TASK_INDEX. Reuses the per-model venvs of run_cinematic_tasks_slurm.sh
# (.venv-cinematic-<key>, already built), so no installs happen here.
#
# usage (mteb repo root, branch feat/cinematic-camera-tasks):
#   sbatch scripts/run_camerabench_zeroshot_pilot_slurm.sh
#   sbatch --array=2,5 scripts/run_camerabench_zeroshot_pilot_slurm.sh   # reruns
#
#SBATCH --job-name=mteb-zs-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-7%4
#SBATCH --output=slurm-log/slurm-%x-%A_%a.out

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUTDIR="${ZS_OUTDIR:-${REPO_ROOT}/results_camerabench_zeroshot_pilot}"

# model|venv key|batch size (same values as MODELS in run_cinematic_tasks_slurm.sh)
MODELS=(
  "Qwen/Qwen3-VL-Embedding-2B|qwen3-vl-2b|8"
  "OpenGVLab/ViCLIP-L-14-hf|video-tf4x|16"
)
TASKS=(CameraBenchSteadinessZeroShot CameraBenchSpeedZeroShot CameraBenchRotationZeroShot CameraBenchTranslationZeroShot)

MODEL_INDEX=$((SLURM_ARRAY_TASK_ID / ${#TASKS[@]}))
TASK="${TASKS[$((SLURM_ARRAY_TASK_ID % ${#TASKS[@]}))]}"
(( MODEL_INDEX < ${#MODELS[@]} )) || { echo "array index ${SLURM_ARRAY_TASK_ID} is beyond the grid" >&2; exit 1; }
IFS='|' read -r MODEL KEY BATCH <<< "${MODELS[${MODEL_INDEX}]}"
VENV_DIR="${REPO_ROOT}/.venv-cinematic-${KEY}"
[[ -x "${VENV_DIR}/bin/mteb" ]] || { echo "missing venv ${VENV_DIR}" >&2; exit 1; }

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_URL_MIRROR="${HF_URL_MIRROR-/home/niklas/isaac/hf-url-mirror}"   # prefetched clips; HF_URL_MIRROR= disables
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"   # current task code without rebuilding the venv
if [[ -f "${REPO_ROOT}/.env" ]]; then set -a; source "${REPO_ROOT}/.env"; set +a; fi
mkdir -p "${OUTDIR}"

echo "Element ${SLURM_ARRAY_TASK_ID}: ${TASK} on ${MODEL}, node $(hostname), results in ${OUTDIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/mteb_run_mirrored.py" run \
    -m "${MODEL}" \
    -t "${TASK}" \
    --device cuda \
    --batch_size "${BATCH}" \
    --num_proc "${NUM_PROC:-1}" \
    --overwrite-strategy "${OVERWRITE_STRATEGY:-only-missing}" \
    --output_folder "${OUTDIR}"
