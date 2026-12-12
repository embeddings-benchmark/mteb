#!/bin/bash
# Runs the 7 Cinematic(image) tasks on five more image-text models (all have full MIEB(lite) results on the results repo's main),
# one GPU per (model, task) pair. Goal: take the image benchmark from 18 models to 23.
#
# Element index = MODEL_INDEX * 7 + TASK_INDEX:
#   0 laion/CLIP-ViT-bigG-14-laion2B-39B-b160k   1 laion/CLIP-ViT-H-14-laion2B-s32B-b79K   2 laion/CLIP-ViT-g-14-laion2B-s34B-b88K
#   3 QuanSun/EVA02-CLIP-bigE-14                 4 QuanSun/EVA02-CLIP-bigE-14-plus
# (jina-embeddings-v5-omni-nano is not here: its 7 image results already exist on the results repo's video-cinematics branch.)
#
# Reuses the existing venv .venv-cinematic-video-tf4x (it already has open_clip and timm); it builds nothing, because rebuilding
# a venv under running jobs would break them. The EVA models additionally need the EVA repo at <repo>/EVA, cloned here once.
#
# Copy this file and run_image_task.py into <repo>/scripts/ of the mteb checkout, then, from the repo root:
#   srun --gres=gpu:1 --mem=64G -c 8 .venv-cinematic-video-tf4x/bin/python scripts/run_image_task.py -m laion/CLIP-ViT-H-14-laion2B-s32B-b79K --check
#   srun ... (same, QuanSun/EVA02-CLIP-bigE-14 --check)       # smoke tests first: the EVA path is the untested one
#   sbatch scripts/run_cinematic_image_extra_slurm.sh                   # 35 jobs, 12 at a time
#   sbatch --array=0-6 scripts/run_cinematic_image_extra_slurm.sh       # one model (here bigG); 21-27 bigE, 28-34 bigE-plus
#
#SBATCH --job-name=mteb-image-extra
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-34%12
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

# name | encode batch size (EVA bigE ~18 GB of weights; lower the batch if a model runs out of memory)
MODELS=(
    "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k|32"
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K|32"
    "laion/CLIP-ViT-g-14-laion2B-s34B-b88K|32"
    "QuanSun/EVA02-CLIP-bigE-14|16"
    "QuanSun/EVA02-CLIP-bigE-14-plus|16"
)
TASKS=(ShotBenchShotSizeProbe ShotBenchFramingProbe ShotBenchAngleProbe ShotBenchLensProbe ShotBenchCompositionProbe FilmShotScaleProbe ShotFinderStyleColourRetrieval)

MODEL_INDEX=$((SLURM_ARRAY_TASK_ID / ${#TASKS[@]}))
TASK="${TASKS[$((SLURM_ARRAY_TASK_ID % ${#TASKS[@]}))]}"
if (( MODEL_INDEX >= ${#MODELS[@]} )); then echo "array index ${SLURM_ARRAY_TASK_ID} is out of range" >&2; exit 1; fi
IFS='|' read -r MODEL MODEL_BATCH <<< "${MODELS[${MODEL_INDEX}]}"

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"
VENV_DIR="${REPO_ROOT}/.venv-cinematic-video-tf4x"
# Our cinematic results live here (the other results folder is a copy of the results repo's main)
RESULTS_DIR="${RESULTS_DIR:-/home/niklas/isaac/results-video-cinematics}"
BATCH_SIZE="${BATCH_SIZE:-${MODEL_BATCH}}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -f "${REPO_ROOT}/.env" ]]; then set -a; source "${REPO_ROOT}/.env"; set +a; fi

if [[ ! -x "${VENV_DIR}/bin/python" ]] || ! ls "${VENV_DIR}"/.ready-* >/dev/null 2>&1; then
    echo "${VENV_DIR} is missing or not built: run scripts/run_cinematic_tasks_slurm.sh for a video-tf4x model (e.g. VLM2Vec-V2.0) first" >&2
    exit 1
fi

# EVA-CLIP code (the mteb loader looks for <cwd>/EVA/EVA-CLIP/rei). xformers, apex and deepspeed are optional there.
if [[ "${MODEL}" == QuanSun/* ]]; then
    (
        flock 9
        [[ -d "${REPO_ROOT}/EVA/EVA-CLIP/rei" ]] || git clone --depth 1 https://github.com/baaivision/EVA.git "${REPO_ROOT}/EVA"
    ) 9>"${REPO_ROOT}/EVA.lock"
fi

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"   # current task code without a venv rebuild
mkdir -p "${RESULTS_DIR}"
echo "Element ${SLURM_ARRAY_TASK_ID}: ${TASK} on ${MODEL} (cuda), node $(hostname), results in ${RESULTS_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/run_image_task.py" \
    -m "${MODEL}" -t "${TASK}" -o "${RESULTS_DIR}" \
    --batch-size "${BATCH_SIZE}" --overwrite-strategy "${OVERWRITE_STRATEGY:-only-missing}"
