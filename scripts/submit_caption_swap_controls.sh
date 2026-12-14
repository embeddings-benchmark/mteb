#!/bin/bash
# Submits the swapped-video control and the constant-video (text-only) control of CameraBenchCaptionSwap
# for the four local models and the two API models (Gemini, Voyage; no GPU). Each text-only job waits for its swap job, because it reuses the
# real-video predictions the swap job writes.
#
# usage (from the repository root, on the login node):
#   bash scripts/submit_caption_swap_controls.sh                 # all four models
#   bash scripts/submit_caption_swap_controls.sh lco e5          # only some (vp gve lco e5 gemini voyage)
#   TAG=v3 bash scripts/submit_caption_swap_controls.sh          # other output folders (swap-control-v3, text-only-control-v3)
#
# The jobs source <repo>/.env (API keys for Gemini and Voyage) before running.
# Outputs: swap-control-${TAG}/<model>/summary.json and text-only-control-${TAG}/<model>/summary.json

set -euo pipefail

TAG="${TAG:-v2}"
SWAP_DIR="swap-control-${TAG}"
TEXT_DIR="text-only-control-${TAG}"

# key | model id | venv key | batch size | GPUs
MODELS=(
    "vp|google/videoprism-lvt-large-f8r288|video-tf5|4|1"
    "gve|Alibaba-NLP/GVE-7B|video-tf4x|4|1"
    "lco|LCO-Embedding/LCO-Embedding-Omni-7B|lco-omni-7b|1|1"
    "e5|Haon-Chen/e5-omni-7B|e5-omni-7b|4|1"
    "gemini|google/gemini-embedding-2|gemini-embedding-2|8|0"
    "voyage|mongodb/voyage-multimodal-3.5|voyage-multimodal-3.5|8|0"
)

WANTED=("$@")

for row in "${MODELS[@]}"; do
    IFS='|' read -r key model venv batch gpus <<< "${row}"
    if [ "${#WANTED[@]}" -gt 0 ] && [[ ! " ${WANTED[*]} " =~ " ${key} " ]]; then
        continue
    fi
    python=".venv-cinematic-${venv}/bin/python"
    if [ ! -x "${python}" ]; then
        echo "skip ${key}: ${python} not found" >&2
        continue
    fi

    swap_job=$(sbatch --parsable --gres=gpu:${gpus} --mem=64G --time=04:00:00 --job-name="swap-${TAG}-${key}" \
        --wrap="set -a; [ -f .env ] && . ./.env; set +a; PYTHONPATH=\$PWD ${python} scripts/camerabench_swap_control.py --model ${model} --batch_size ${batch} --output_folder ${SWAP_DIR}")
    text_job=$(sbatch --parsable --dependency="afterok:${swap_job}" --gres=gpu:${gpus} --mem=64G --time=02:00:00 --job-name="txt-${TAG}-${key}" \
        --wrap="set -a; [ -f .env ] && . ./.env; set +a; PYTHONPATH=\$PWD ${python} scripts/camerabench_text_only_control.py --model ${model} --batch_size ${batch} --output_folder ${TEXT_DIR} --swap_folder ${SWAP_DIR}")
    echo "${key}: swap job ${swap_job}, text-only job ${text_job} (after ${swap_job})"
done
