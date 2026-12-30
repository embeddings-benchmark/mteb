#!/bin/bash
# Frame-count ablation for CinematicBench: 5 models x 7 tasks x 5 frame counts N in {1, 8, 16, 32, 64} = 175 runs.
# One array element per (model, task, N), so a failing run does not stop the others. See run_frame_sweep.py for the
# grid (edit the MODELS, TASKS, NS lists there and keep --array below at 0..(runs-1)); print it with
#   python run_frame_sweep.py --list
#
# Element index = (MODEL_INDEX * n_tasks + TASK_INDEX) * n_N + N_INDEX, with the order of the lists in run_frame_sweep.py.
#
# Needs: the checkout of the mteb branch feat/cinematic-camera-tasks as the working directory (copy this script and
# run_frame_sweep.py into <repo>/scripts/ or call them from here with the checkout as SLURM_SUBMIT_DIR), and the
# per-model venvs .venv-cinematic-<key> that scripts/run_cinematic_tasks_slurm.sh builds (qwen3-vl-2b, qwen3-vl-8b,
# e5-omni-3b, e5-omni-7b, video-tf5). This script does not build venvs: run the main script for each model once first.
#
# usage (from the mteb repository root):
#   sbatch scripts/run_cinematic_frame_sweep_slurm.sh                         # all 175 runs, 12 at a time
#   sbatch --array=0-34 scripts/run_cinematic_frame_sweep_slurm.sh            # one model (first one in the list)
#   sbatch --array=3,17 scripts/run_cinematic_frame_sweep_slurm.sh            # only some runs (reruns)
#   RESULTS_DIR=/path/to/frames sbatch scripts/run_cinematic_frame_sweep_slurm.sh
# Results: ${RESULTS_DIR}/frames-<N>/results/<model>/<revision>/<Task>.json, one ResultCache per N, so the default-setting
# results (fps 1 or 2) are never overwritten. The default-setting score is the reference point of the sweep.
#
#SBATCH --job-name=mteb-frame-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-174%12
#SBATCH --output=slurm-log/slurm-%x-%A_%a.out

set -euo pipefail

REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SWEEP_PY="${SWEEP_PY:-${REPO_ROOT}/scripts/run_frame_sweep.py}"
RESULTS_DIR="${RESULTS_DIR:-/home/niklas/isaac/results-frame-sweep}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"   # run the checked-out mteb, as the main script does

# resolve the array element to (model, venv key, task, N) from the grid in run_frame_sweep.py (any python3 will do,
# the listing mode imports nothing heavy)
LINE="$(python3 "${SWEEP_PY}" --list 2>/dev/null | awk -F'\t' -v i="${SLURM_ARRAY_TASK_ID}" '$1 == i')"
if [[ -z "${LINE}" ]]; then echo "array index ${SLURM_ARRAY_TASK_ID} is beyond the grid" >&2; exit 1; fi
IFS=$'\t' read -r _ MODEL MODEL_KEY TASK NLABEL BLABEL <<< "${LINE}"
N="${NLABEL#N=}"
VENV_DIR="${REPO_ROOT}/.venv-cinematic-${MODEL_KEY}"
[[ -x "${VENV_DIR}/bin/python" ]] || { echo "missing venv ${VENV_DIR}: run scripts/run_cinematic_tasks_slurm.sh for ${MODEL} first" >&2; exit 1; }

echo "Element ${SLURM_ARRAY_TASK_ID}: ${TASK} on ${MODEL} with ${N} frames (cuda), node $(hostname), results in ${RESULTS_DIR}/frames-${N}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
mkdir -p "${RESULTS_DIR}"

BATCH_ARGS=()
[[ -n "${BATCH_SIZE:-}" ]] && BATCH_ARGS=(--batch-size "${BATCH_SIZE}")   # BATCH_SIZE=2 sbatch ... overrides the default
"${VENV_DIR}/bin/python" "${SWEEP_PY}" \
    -m "${MODEL}" -t "${TASK}" -n "${N}" \
    --num-proc "${NUM_PROC:-1}" \
    --overwrite-strategy "${OVERWRITE_STRATEGY:-only-missing}" \
    -o "${RESULTS_DIR}" "${BATCH_ARGS[@]}"
