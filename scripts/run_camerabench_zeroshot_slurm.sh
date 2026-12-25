#!/bin/bash
# CameraBench zero-shot tasks (Steadiness, Speed, Rotation, Translation) on the video models with a text tower:
# 23 models x 4 tasks = 92 array elements; element index = MODEL_INDEX * 4 + TASK_INDEX.
# One encode per (model, task) scores phrasing sets A, B, C and the controls (see camerabench_zeroshot.py).
# Results go to results_camerabench_zeroshot/ (override: ZS_OUTDIR), NOT the usual results folder.
# Reuses the per-model venvs of run_cinematic_tasks_slurm.sh (.venv-cinematic-<key>, already built): nothing is installed here.
# Left out on purpose: audio-visual binding models (ebind-full, pe-av-*), API models (gemini, voyage), image-text models
# (clip, siglip: no video input) and Mistral-Multimodal-Embed-1B (its venv was never built).
#
# usage (mteb repo root, branch feat/cinematic-camera-tasks):
#   sbatch scripts/run_camerabench_zeroshot_slurm.sh
#   sbatch --array=8-11 scripts/run_camerabench_zeroshot_slurm.sh        # one model (here LCO-Omni-7B, index 2)
#   OVERWRITE_STRATEGY=always sbatch --array=5,9 scripts/run_camerabench_zeroshot_slurm.sh   # redo cells
#
#SBATCH --job-name=mteb-zs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --array=0-91%8
#SBATCH --output=slurm-log/slurm-%x-%A_%a.out

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUTDIR="${ZS_OUTDIR:-${REPO_ROOT}/results_camerabench_zeroshot}"

# model|venv key|batch size (same values as MODELS in run_cinematic_tasks_slurm.sh)
MODELS=(
  "Qwen/Qwen3-VL-Embedding-8B|qwen3-vl-8b|4"                          # 0
  "Qwen/Qwen3-VL-Embedding-2B|qwen3-vl-2b|8"                          # 1
  "LCO-Embedding/LCO-Embedding-Omni-7B|lco-omni-7b|1"                 # 2
  "LCO-Embedding/LCO-Embedding-Omni-3B|lco-omni-3b|1"                 # 3
  "Haon-Chen/e5-omni-7B|e5-omni-7b|4"                                 # 4
  "BidirLM/BidirLM-Omni-2.5B-Embedding|bidirlm-omni-2.5b|8"           # 5
  "jinaai/jina-embeddings-v5-omni-small|jina-v5-omni-small|8"         # 6
  "jinaai/jina-embeddings-v5-omni-nano|jina-v5-omni-nano|8"           # 7
  "Haon-Chen/e5-omni-3B|e5-omni-3b|4"                                 # 8
  "nvidia/omni-embed-nemotron-3b|omni-embed-nemotron-3b|4"            # 9
  "nvidia/Cosmos-Embed1-448p|video-tf4|4"                             # 10
  "google/videoprism-lvt-large-f8r288|video-tf5|4"                    # 11
  "OpenGVLab/InternVideo2-CLIP-1B-224p-f8|video-tf4x|2"               # 12
  "OpenGVLab/ViCLIP-L-14-hf|video-tf4x|16"                            # 13
  "VLM2Vec/VLM2Vec-V2.0|video-tf4x|4"                                 # 14
  "Alibaba-NLP/GVE-7B|video-tf4x|4"                                   # 15
  "LanguageBind/LanguageBind_Video_FT|languagebind|16"                # 16
  "zhibinlan/UME-R1-2B|ume-r1|4"                                      # 17
  "zhibinlan/UME-R1-7B|ume-r1|2"                                      # 18
  "Tevatron/OmniEmbed-v0.1|omni-embed-v01|2"                          # 19
  "microsoft/xclip-base-patch32|video-tf4x|16"                        # 20
  "microsoft/xclip-base-patch16|video-tf4x|16"                        # 21
  "microsoft/xclip-large-patch14|video-tf4x|8"                        # 22
)
TASKS=(CameraBenchSteadinessZeroShot CameraBenchSpeedZeroShot CameraBenchRotationZeroShot CameraBenchTranslationZeroShot)

MODEL_INDEX=$((SLURM_ARRAY_TASK_ID / ${#TASKS[@]}))
TASK="${TASKS[$((SLURM_ARRAY_TASK_ID % ${#TASKS[@]}))]}"
(( MODEL_INDEX < ${#MODELS[@]} )) || { echo "array index ${SLURM_ARRAY_TASK_ID} is beyond the grid" >&2; exit 1; }
IFS='|' read -r MODEL KEY BATCH <<< "${MODELS[${MODEL_INDEX}]%%#*}"
BATCH="${BATCH%% *}"
VENV_DIR="${REPO_ROOT}/.venv-cinematic-${KEY}"
[[ -x "${VENV_DIR}/bin/python" ]] || { echo "missing venv ${VENV_DIR}" >&2; exit 1; }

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
