#!/bin/bash
# Matched-frame caption swap: 13 variable-frame models x 2 tasks at N frames (default 8) = 26 array elements.
# Results go to results_matched_frame_caption_swap/ (override: MFCS_OUTDIR), NOT the usual results cache.
# Element i = line i of `matched_frame_caption_swap.py --dry-run --n N` (stable order, done jobs are skipped by the runner).
# For several budgets: NS="4 8 16" -> 78 elements, sbatch --array=0-77%12.
#
# usage (mteb repo root, branch feat/cinematic-camera-tasks, per-model venvs .venv-cinematic-<key> already built):
#   sbatch scripts/matched_frame_caption_swap/run_matched_frame_caption_swap_slurm.sh
#   sbatch --array=3,7 scripts/matched_frame_caption_swap/run_matched_frame_caption_swap_slurm.sh   # reruns
# afterwards: python scripts/matched_frame_caption_swap/matched_frame_caption_swap.py --summarize --n 8
#
#SBATCH --job-name=mteb-matched-frames
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-25%12
#SBATCH --output=slurm-log/slurm-%x-%A_%a.out

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PY_SCRIPT="${REPO_ROOT}/scripts/matched_frame_caption_swap/matched_frame_caption_swap.py"
NS="${NS:-8}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_URL_MIRROR="${HF_URL_MIRROR-/home/niklas/isaac/hf-url-mirror}"   # prefetched clips; HF_URL_MIRROR= disables
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# model -> venv key (same keys as scripts/run_cinematic_tasks_slurm.sh)
declare -A KEY=(
  ["Alibaba-NLP/GVE-7B"]=video-tf4x
  ["BidirLM/BidirLM-Omni-2.5B-Embedding"]=bidirlm-omni-2.5b
  ["Haon-Chen/e5-omni-3B"]=e5-omni-3b
  ["Haon-Chen/e5-omni-7B"]=e5-omni-7b
  ["LCO-Embedding/LCO-Embedding-Omni-3B"]=lco-omni-3b
  ["LCO-Embedding/LCO-Embedding-Omni-7B"]=lco-omni-7b
  ["Qwen/Qwen3-VL-Embedding-2B"]=qwen3-vl-2b
  ["Qwen/Qwen3-VL-Embedding-8B"]=qwen3-vl-8b
  ["Tevatron/OmniEmbed-v0.1"]=omni-embed-v01
  ["nvidia/omni-embed-nemotron-3b"]=omni-embed-nemotron-3b
  ["facebook/pe-av-large"]=video-tf5
  ["facebook/pe-av-base"]=video-tf5
  ["facebook/pe-av-small"]=video-tf5
)

# the listing mode imports nothing heavy; any python3 works
LINE="$(python3 "${PY_SCRIPT}" --dry-run --n ${NS} 2>/dev/null | awk -F'\t' -v i="${SLURM_ARRAY_TASK_ID}" 'NR == i + 1')"
[[ -n "${LINE}" ]] || { echo "array index ${SLURM_ARRAY_TASK_ID} is beyond the grid" >&2; exit 1; }
IFS=$'\t' read -r _ MODEL TASK NLABEL _ <<< "${LINE}"
N="${NLABEL#N=}"
VENV_KEY="${KEY[${MODEL}]:-}"
[[ -n "${VENV_KEY}" ]] || { echo "no venv key for ${MODEL}; add it to KEY" >&2; exit 1; }
VENV_DIR="${REPO_ROOT}/.venv-cinematic-${VENV_KEY}"
[[ -x "${VENV_DIR}/bin/python" ]] || { echo "missing venv ${VENV_DIR}" >&2; exit 1; }

echo "Element ${SLURM_ARRAY_TASK_ID}: ${TASK} on ${MODEL}, ${N} frames, node $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"${VENV_DIR}/bin/python" "${PY_SCRIPT}" --run -m "${MODEL}" -t "${TASK}" -n "${N}"
