#!/bin/bash
# Runs the cinematic / camera-movement video tasks on the random baseline encoder, on CPU only.
# One array element per task, so a failing task does not stop the others.
#
# usage (from the repository root, so that the venv and results folder resolve):
#   sbatch scripts/run_cinematic_tasks_slurm.sh
#   sbatch --array=0,3 scripts/run_cinematic_tasks_slurm.sh      # only some tasks (indices into TASKS below)
#   RESULTS_DIR=/path/to/results sbatch scripts/run_cinematic_tasks_slurm.sh
#
# Needs on the node: network access to huggingface.co, and torchcodec able to load FFmpeg
# (FFmpeg 4-9 on the library path), because the tasks decode video clips.
#
#SBATCH --job-name=mteb-cinematic
#SBATCH --partition=slinky
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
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
REPO_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_DIR}/results}"

cd "${REPO_DIR}"
if [ -f .venv/bin/activate ]; then
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

echo "Task ${SLURM_ARRAY_TASK_ID}: ${TASK} on ${MODEL} (cpu), node $(hostname), results in ${RESULTS_DIR}"

mteb run \
    --model "${MODEL}" \
    --tasks "${TASK}" \
    --device cpu \
    --output-folder "${RESULTS_DIR}"
