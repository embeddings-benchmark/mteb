#!/bin/bash
# Runs the cinematic / camera-movement video tasks on the random baseline encoder, on CPU only.
# One array element per task, so a failing task does not stop the others.
#
# usage (from the repository root, so that the venv and results folder resolve):
#   sbatch scripts/run_cinematic_tasks_slurm.sh                  # no partition: routing picks Owner/Guest
#   sbatch --array=0,3 scripts/run_cinematic_tasks_slurm.sh      # only some tasks (indices into TASKS below)
#   RESULTS_DIR=/path/to/results sbatch scripts/run_cinematic_tasks_slurm.sh
#
# The first array element builds a venv (.venv-cinematic) with uv and installs this repository with the
# `video`, `image` and `audio` extras; the others wait for it. Needs on the node: uv, network access to
# huggingface.co, and FFmpeg that torchcodec can load (FFmpeg 4-9), because the tasks decode video clips.
#
#SBATCH --job-name=mteb-cinematic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --array=0-20
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

MODEL="mteb/baseline-random-encoder"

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
)

TASK="${TASKS[${SLURM_ARRAY_TASK_ID}]}"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${REPO_ROOT}/.venv-cinematic"
RESULTS_DIR="${RESULTS_DIR:-/home/niklas/isaac/results}"

# ── create venv and install deps (once; array elements wait on the lock) ─────
# The random baseline needs torchaudio even for video-only tasks, hence the audio extra.
EXTRAS="video,image,audio"
READY="${VENV_DIR}/.ready-${EXTRAS//,/-}"
(
    flock 9
    if [[ ! -f "${READY}" ]]; then
        [[ -d "${VENV_DIR}" ]] || uv venv "${VENV_DIR}"
        uv pip install --python "${VENV_DIR}/bin/python" "${REPO_ROOT}[${EXTRAS}]"
        touch "${READY}"
    fi
) 9>"${REPO_ROOT}/.venv-cinematic.lock"

# ── run ───────────────────────────────────────────────────────────────────────
mkdir -p "${RESULTS_DIR}"

echo "Task ${SLURM_ARRAY_TASK_ID}: ${TASK} on ${MODEL} (cpu), node $(hostname), results in ${RESULTS_DIR}"

"${VENV_DIR}/bin/mteb" run \
    -m "${MODEL}" \
    -t "${TASK}" \
    --device cpu \
    --output_folder "${RESULTS_DIR}"
