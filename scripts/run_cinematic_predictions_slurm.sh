#!/bin/bash
# Reruns the Cinematic tasks with saved predictions on nine models (error analysis, paper Sec. 4.6), one GPU per (model, task).
# Same settings as the main runs, so the saved errors match the reported scores. Output goes to a NEW folder; the main results
# folder is not touched (overwrite_strategy is "always" inside run_cinematic_predictions.py).
#
# Element index: 0-111 = VIDEO_MODEL_INDEX * 16 + VIDEO_TASK_INDEX, 112-125 = 112 + IMAGE_MODEL_INDEX * 7 + IMAGE_TASK_INDEX.
#   video models: 0 e5-omni-7B  1 GVE-7B  2 VLM2Vec-V2.0  3 videoprism-lvt-large  4 InternVideo2-CLIP-1B  5 pe-av-large  6 xclip-base-patch32
#   image models: 0 siglip-so400m-patch14-384  1 CLIP-ViT-H-14 (laion)
# Does not build venvs: it reuses .venv-cinematic-<key>, built by run_cinematic_tasks_slurm.sh / run_cinematic_image_extra_slurm.sh.
#
# Copy this file, run_cinematic_predictions.py and write_gold.py into <repo>/scripts/ of the mteb checkout, then, from the repo root:
#   SMOKE=1 sbatch --array=0,5,112 scripts/run_cinematic_predictions_slurm.sh   # one small task per path first (see SMOKE below)
#   sbatch scripts/run_cinematic_predictions_slurm.sh                           # all 126 elements, 12 at a time
#   sbatch --array=0-15 scripts/run_cinematic_predictions_slurm.sh              # one model (here e5-omni-7B)
#   PRED_DIR=/path sbatch ...                                                   # another output folder
# Retrieval and swap predictions are cut to the top 100 documents per query (--top-k, default 100; 0 keeps all).
# After the runs (CPU, any node with an mteb venv):  python scripts/write_gold.py -o $PRED_DIR
# SMOKE=1 keeps the model of each element but runs CameraBenchSteadinessProbe / ShotBenchShotSizeProbe (or $SMOKE_TASK) and writes to $PRED_DIR/smoke.
# Element 16*m picks video model m, so SMOKE=1 --array=0,16,32,48,64,80,96 tests each video model once.
#
#SBATCH --job-name=mteb-cinematic-pred
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-125%12
#SBATCH --output=slurm-log/slurm-%x-%A_%a.out

set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

# name | venv key | batch size (as in run_cinematic_tasks_slurm.sh)
VIDEO_MODELS=(
    "Haon-Chen/e5-omni-7B|e5-omni-7b|4"
    "Alibaba-NLP/GVE-7B|video-tf4x|4"
    "VLM2Vec/VLM2Vec-V2.0|video-tf4x|4"
    "google/videoprism-lvt-large-f8r288|video-tf5|4"
    "OpenGVLab/InternVideo2-CLIP-1B-224p-f8|video-tf4x|2"
    "facebook/pe-av-large|video-tf5|2"
    "microsoft/xclip-base-patch32|video-tf4x|16"
)
VIDEO_TASKS=(CameraBenchSteadinessProbe CameraBenchSpeedProbe CameraBenchRotationProbe CameraBenchTranslationProbe
    CameraBenchRotationSingleTagProbe CameraBenchTranslationSingleTagProbe ShotBenchMovementProbe ACaMBenchMovementProbe VADBTagProbe
    CameraBenchT2VRetrieval CameraBenchSameSourceRetrieval CHAIAspectRetrieval CineCapBenchRetrieval VriptCameraRetrieval
    CameraBenchCaptionSwap CHAICaptionSwap)
IMAGE_MODELS=(
    "google/siglip-so400m-patch14-384|image-clip|32"
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K|image-openclip|32"
)
IMAGE_TASKS=(ShotBenchShotSizeProbe ShotBenchFramingProbe ShotBenchAngleProbe ShotBenchLensProbe ShotBenchCompositionProbe FilmShotScaleProbe
    ShotFinderStyleColourRetrieval)

I="${SLURM_ARRAY_TASK_ID}"
if (( I < 112 )); then
    ENTRY="${VIDEO_MODELS[$((I / 16))]}"; TASK="${VIDEO_TASKS[$((I % 16))]}"
else
    J=$((I - 112)); ENTRY="${IMAGE_MODELS[$((J / 7))]}"; TASK="${IMAGE_TASKS[$((J % 7))]}"
fi
IFS='|' read -r MODEL MODEL_KEY MODEL_BATCH <<< "${ENTRY}"

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${REPO_ROOT}"
VENV_DIR="${REPO_ROOT}/.venv-cinematic-${MODEL_KEY}"
[[ -x "${VENV_DIR}/bin/python" ]] || { echo "missing venv ${VENV_DIR}: build it with the main run script for ${MODEL} first" >&2; exit 1; }
PRED_DIR="${PRED_DIR:-/home/niklas/isaac/predictions-cinematics}"
if [[ "${SMOKE:-0}" == "1" ]]; then
    PRED_DIR="${PRED_DIR}/smoke"
    # The model still comes from the element index (I / 16 for video); only the task is replaced.
    # SMOKE_TASK picks another task, e.g. a multilabel (VADBTagProbe) or retrieval (CHAIAspectRetrieval) one.
    if [[ -n "${SMOKE_TASK:-}" ]]; then TASK="${SMOKE_TASK}"
    elif (( I < 112 )); then TASK=CameraBenchSteadinessProbe
    else TASK=ShotBenchShotSizeProbe; fi
fi
mkdir -p "${PRED_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Hub video URLs (CameraBench, CHAI, CineCap) are read from this local mirror, see scripts/prefetch_hf_urls.py
export HF_URL_MIRROR="${HF_URL_MIRROR:-/home/niklas/isaac/hf-url-mirror}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -f "${REPO_ROOT}/.env" ]]; then set -a; source "${REPO_ROOT}/.env"; set +a; fi

echo "Element ${I}: ${TASK} on ${MODEL} (cuda), node $(hostname), predictions in ${PRED_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# OFFLINE MODE IS OFF BY DEFAULT (HF_OFFLINE=1 turns it on): it broke e5-omni (its processor lost the <|VIDEO|> token) and the dataset
# revision lookup. Hugging Face rate-limits the shared account (429, 5000 requests per 5 minutes) when many elements start at once. Most of
# those requests are cache revision checks, not downloads, so run offline (everything is in the Hub cache). Four tasks list a
# remote zip over the network and need the Hub: they stay online and rely on the retry. If an offline attempt fails (e.g. a file
# is missing from the cache) the later attempts go online.
ONLINE_TASKS=" ShotBenchMovementProbe ACaMBenchMovementProbe VriptCameraRetrieval VADBTagProbe "
for ATTEMPT in 1 2 3 4 5 6; do
    if [[ "${ONLINE_TASKS}" != *" ${TASK} "* && ${ATTEMPT} -le 2 && "${HF_OFFLINE:-0}" == "1" ]]; then
        export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    else
        unset HF_HUB_OFFLINE HF_DATASETS_OFFLINE TRANSFORMERS_OFFLINE
    fi
    if "${VENV_DIR}/bin/python" scripts/run_cinematic_predictions.py -m "${MODEL}" -t "${TASK}" -o "${PRED_DIR}" \
        --batch-size "${BATCH_SIZE:-${MODEL_BATCH}}" --num-proc "${NUM_PROC:-1}" --device cuda; then exit 0; fi
    echo "attempt ${ATTEMPT} failed; waiting 6 minutes before retrying" >&2
    sleep 360
done
exit 1
