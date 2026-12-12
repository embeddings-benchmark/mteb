#!/bin/bash
# Runs benchmark tasks on mistralai/Mistral-Multimodal-Embed-1B ("Clipstral"), one GPU per job, in its own
# venv (.venv-clipstral) built with uv. One array element per task, so the tasks run in parallel and a
# failing task does not stop the others.
#
# TASK_SET picks the tasks (default mieb):
#   mieb       the tasks of the benchmark in BENCHMARK (default "MIEB(Multilingual)", 130 tasks), sorted by name;
#              element i is the i-th name. Another benchmark needs a matching --array (MIEB(eng) 125, MIEB(lite) 51).
#   cinematic  the 23 cinematic / camera-movement tasks of scripts/run_cinematic_tasks_slurm.sh (not on main yet)
#
# usage (from the repository root, so that the venv and results folder resolve):
#   sbatch scripts/run_clipstral_slurm.sh                                     # MIEB(Multilingual), 16 at a time
#   sbatch --array=0,5,9 scripts/run_clipstral_slurm.sh                       # only some tasks (reruns)
#   BENCHMARK="MIEB(lite)" sbatch --array=0-50%16 scripts/run_clipstral_slurm.sh
#   TASK_SET=cinematic sbatch --array=0-22%8 scripts/run_clipstral_slurm.sh
#   RESULTS_DIR=/path/to/results sbatch scripts/run_clipstral_slurm.sh
#   OVERWRITE_STRATEGY=always sbatch --array=3 scripts/run_clipstral_slurm.sh
#   BATCH_SIZE=4 sbatch scripts/run_clipstral_slurm.sh                        # if it runs out of memory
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
#SBATCH --array=0-129%16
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

TASK_SET="${TASK_SET:-mieb}"
BENCHMARK="${BENCHMARK:-MIEB(Multilingual)}"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${REPO_ROOT}/.venv-clipstral"
RESULTS_DIR="${RESULTS_DIR:-/home/niklas/isaac/results}"
if [[ "${TASK_SET}" == "cinematic" ]]; then DEFAULT_BATCH=8; else DEFAULT_BATCH=32; fi   # video batches are memory heavy
BATCH_SIZE="${BATCH_SIZE:-${DEFAULT_BATCH}}"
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

# ── pick the task ─────────────────────────────────────────────────────────────
mkdir -p "${RESULTS_DIR}"

# The venv holds a copy of mteb from the day it was built; put the checkout first on the path so that
# every run uses the current code (a `git pull` is then enough, no venv rebuild).
# scripts/clipstral_site/sitecustomize.py lets PIL load the one truncated image in MemotionT2IRetrieval.
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/scripts/clipstral_site${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "${TASK_SET}" == "cinematic" ]]; then
    if (( SLURM_ARRAY_TASK_ID >= ${#TASKS[@]} )); then
        echo "array index ${SLURM_ARRAY_TASK_ID} is beyond the ${#TASKS[@]} cinematic tasks" >&2
        exit 1
    fi
    TASK="${TASKS[${SLURM_ARRAY_TASK_ID}]}"
else
    # element i = the i-th task name of the benchmark, sorted so the mapping is stable across jobs
    TASK="$("${VENV_DIR}/bin/python" -c '
import sys, mteb
names = sorted(t.metadata.name for t in mteb.get_benchmark(sys.argv[1]).tasks)
i = int(sys.argv[2])
if i >= len(names):
    sys.exit(f"array index {i} is beyond the {len(names)} tasks of {sys.argv[1]}")
print(names[i])
' "${BENCHMARK}" "${SLURM_ARRAY_TASK_ID}")"
fi

echo "Element ${SLURM_ARRAY_TASK_ID} (${TASK_SET}): ${TASK} on ${MODEL} (cuda), node $(hostname), results in ${RESULTS_DIR}"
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
