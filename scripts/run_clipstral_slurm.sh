#!/bin/bash
# Runs the cinematic / camera-movement tasks on mistralai/Mistral-Multimodal-Embed-1B ("Clipstral"),
# one GPU per job, in its own venv (.venv-clipstral) built with uv.
# One array element per task, so a failing task does not stop the others. The task list is the one of
# scripts/run_cinematic_tasks_slurm.sh; the checkout must contain those tasks (they are not on main yet).
#
# usage (from the repository root, so that the venv and results folder resolve):
#   sbatch scripts/run_clipstral_slurm.sh                       # all 23 tasks, 8 at a time
#   sbatch --array=0,5,9 scripts/run_clipstral_slurm.sh         # only some tasks (reruns)
#   RESULTS_DIR=/path/to/results sbatch scripts/run_clipstral_slurm.sh
#   OVERWRITE_STRATEGY=always sbatch --array=3 scripts/run_clipstral_slurm.sh
#   BATCH_SIZE=4 sbatch scripts/run_clipstral_slurm.sh          # if it runs out of memory on video
#
# The first element builds the venv; the others wait on a lock. Needs on the node: uv, network access to
# huggingface.co, 1 GPU, and FFmpeg that torchcodec can load (FFmpeg 4-9), because the tasks decode video clips.
#
#SBATCH --job-name=mteb-clipstral
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-22%8
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

MODEL="mistralai/Mistral-Multimodal-Embed-1B"
# the extras the model needs (see its ModelMeta), plus audio: torchaudio is imported by the video collators
EXTRAS="video,image,audio,multimodal-sbert,opencv"

TASKS=(
    CameraBenchSteadinessProbe
    CameraBenchSpeedProbe
    CameraBenchRotationProbe
    CameraBenchTranslationProbe
    CameraBenchT2VRetrieval
    CameraBenchCaptionSwap
    CameraBenchSameSourceRetrieval
    ShotBenchMovementProbe
    ShotBenchShotSizeProbe
    ShotBenchFramingProbe
    ShotBenchAngleProbe
    ShotBenchLensProbe
    ShotBenchCompositionProbe
    CHAIAspectRetrieval
    CHAICaptionSwap
    CineCapBenchRetrieval
    ACaMBenchMovementProbe
    FilmShotScaleProbe
    ShotFinderStyleColourRetrieval
    VADBTagProbe
    VriptCameraRetrieval
    CameraBenchRotationSingleTagProbe
    CameraBenchTranslationSingleTagProbe
)

if (( SLURM_ARRAY_TASK_ID >= ${#TASKS[@]} )); then
    echo "array index ${SLURM_ARRAY_TASK_ID} is beyond the ${#TASKS[@]} tasks" >&2
    exit 1
fi
TASK="${TASKS[${SLURM_ARRAY_TASK_ID}]}"

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${REPO_ROOT}/.venv-clipstral"
RESULTS_DIR="${RESULTS_DIR:-/home/niklas/isaac/results}"
BATCH_SIZE="${BATCH_SIZE:-8}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ── create the venv and install deps (once; array elements wait on the lock) ─────────────
# The default PyPI torch is built for a newer CUDA than the cluster driver (CUDA 12.8), so torch comes first
# from the cu128 wheel index; the later install then finds it already satisfied. torchcodec comes from the
# same index (the PyPI build targets CUDA 13); it has torchcodec only up to 0.9.1, built for torch 2.9.
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
TORCH_PINS=("torch==2.9.1" "torchvision==0.24.1" "torchaudio==2.9.1" "torchcodec==0.9.1")
READY="${VENV_DIR}/.ready-${EXTRAS//,/-}-${TORCH_INDEX##*/}-torch291"
# cuDNN 9.10.2 (bundled with torch 2.9.1+cu128) has a Conv3d regression for bf16/fp16; use >= 9.15.
CUDNN_READY="${VENV_DIR}/.cudnn-ge-9.15"
(
    flock 9
    if [[ ! -f "${READY}" ]]; then
        [[ -d "${VENV_DIR}" ]] || uv venv "${VENV_DIR}"
        uv pip install --python "${VENV_DIR}/bin/python" --reinstall \
            --index-url "${TORCH_INDEX}" "${TORCH_PINS[@]}"
        uv pip install --python "${VENV_DIR}/bin/python" "${REPO_ROOT}[${EXTRAS}]"
        rm -f "${CUDNN_READY}"   # the torch install above brought back its own, slow cuDNN
        touch "${READY}"
    fi
    if [[ ! -f "${CUDNN_READY}" ]]; then
        uv pip install --python "${VENV_DIR}/bin/python" --no-deps "nvidia-cudnn-cu12>=9.15"
        touch "${CUDNN_READY}"
    fi
) 9>"${REPO_ROOT}/.venv-clipstral.lock"

# ── run ───────────────────────────────────────────────────────────────────────
mkdir -p "${RESULTS_DIR}"

# The venv holds a copy of mteb from the day it was built; put the checkout first on the path so that
# every run uses the current code (a `git pull` is then enough, no venv rebuild).
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "Element ${SLURM_ARRAY_TASK_ID}: ${TASK} on ${MODEL} (cuda), node $(hostname), results in ${RESULTS_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# NUM_PROC is the number of DataLoader workers; 1 by default because workers pass batches through /dev/shm,
# which is small and shared by every job on the node.
"${VENV_DIR}/bin/mteb" run \
    -m "${MODEL}" \
    -t "${TASK}" \
    --device cuda \
    --batch_size "${BATCH_SIZE}" \
    --num_proc "${NUM_PROC:-1}" \
    --overwrite-strategy "${OVERWRITE_STRATEGY:-only-missing}" \
    --output_folder "${RESULTS_DIR}"
