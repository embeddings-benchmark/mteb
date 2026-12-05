#!/bin/bash
# Computes the descriptive statistics of the cinematic / camera-movement tasks, on CPU only (no GPU).
# One array element per task, so a failing task does not stop the others.
#
# The statistics are written to mteb/descriptive_stats/<TaskType>/<TaskName>.json inside the repository
# checkout (the job puts the checkout first on PYTHONPATH, so the files do not end up in the venv).
# Commit them from the checkout afterwards:  git add mteb/descriptive_stats && git commit
#
# usage (from the repository root):
#   sbatch scripts/run_cinematic_stats_slurm.sh                  # all 21 tasks
#   sbatch --array=4,6 scripts/run_cinematic_stats_slurm.sh      # only some tasks (indices into TASKS below)
#   OVERWRITE=1 sbatch scripts/run_cinematic_stats_slurm.sh      # recompute tasks that already have a file
#
# Builds its own venv (.venv-cinematic-stats) with uv and the same torch / torchcodec pins as the model
# job. Needs on the node: uv, network access to huggingface.co, and FFmpeg that torchcodec can load.
# The job downloads every clip of each task, so the large ones (CineCap at up to 4K, CHAI, Vript) take a while.
#
#SBATCH --job-name=mteb-cinematic-stats
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-20
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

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
VENV_DIR="${REPO_ROOT}/.venv-cinematic-stats"
OVERWRITE="${OVERWRITE:-0}"

# ── create the venv and install deps (once; array elements wait on the lock) ─────
# Same stack as the model job: torch, torchvision, torchaudio and torchcodec from the cu128 index
# (the PyPI torchcodec targets CUDA 13 and fails to load next to it), then this repository.
EXTRAS="video,image,audio"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
TORCH_PINS=("torch==2.9.1" "torchvision==0.24.1" "torchaudio==2.9.1" "torchcodec==0.9.1")
READY="${VENV_DIR}/.ready-${EXTRAS//,/-}-${TORCH_INDEX##*/}-torch291"
(
    flock 9
    if [[ ! -f "${READY}" ]]; then
        [[ -d "${VENV_DIR}" ]] || uv venv "${VENV_DIR}"
        uv pip install --python "${VENV_DIR}/bin/python" --reinstall \
            --index-url "${TORCH_INDEX}" "${TORCH_PINS[@]}"
        uv pip install --python "${VENV_DIR}/bin/python" "${REPO_ROOT}[${EXTRAS}]"
        touch "${READY}"
    fi
) 9>"${REPO_ROOT}/.venv-cinematic-stats.lock"

# ── run ───────────────────────────────────────────────────────────────────────
# The checkout goes first on the path so that `mteb` is imported from it (not from the venv copy) and the
# statistics file lands in the checkout's mteb/descriptive_stats.
export PYTHONPATH="${REPO_ROOT}"
export TASK OVERWRITE

echo "Element ${SLURM_ARRAY_TASK_ID}: descriptive statistics of ${TASK}, node $(hostname)"

cd "${REPO_ROOT}"
"${VENV_DIR}/bin/python" - <<'PY'
import os
import sys

import mteb

task = mteb.get_task(os.environ["TASK"])
path = task.metadata.descriptive_stat_path
print(f"mteb from {mteb.__file__}")
print(f"statistics file: {path}")
if not str(path).startswith(os.getcwd()):
    sys.exit(f"the statistics file is outside the checkout ({os.getcwd()}), refusing to write it")

stats = task.calculate_descriptive_statistics(
    overwrite_results=os.environ["OVERWRITE"] == "1",
    num_proc=int(os.environ.get("SLURM_CPUS_PER_TASK", "1")),
)
if not path.exists():
    sys.exit(f"no statistics file was written to {path}")
for split, split_stats in stats.items():
    print(split, {k: v for k, v in split_stats.items() if not isinstance(v, (dict, list))})
print(f"wrote {path}")
PY
