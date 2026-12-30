#!/bin/bash
# Runs the cinematic / camera-movement video tasks on real embedding models, one GPU per job.
# One array element per (model, task) pair, so a failing pair does not stop the others.
#
# Element index = MODEL_INDEX * 23 + TASK_INDEX (see MODELS and TASKS below):
#   MODEL_INDEX 0 Qwen3-VL-Embedding-8B   1 Qwen3-VL-Embedding-2B   2 LCO-Embedding-Omni-7B
#               3 LCO-Embedding-Omni-3B   4 e5-omni-7B              5 ebind-full
#               6 BidirLM-Omni-2.5B-Embedding   7 jina-embeddings-v5-omni-small
#               8 jina-embeddings-v5-omni-nano  9 e5-omni-3B       10 omni-embed-nemotron-3b
#               11 Cosmos-Embed1-448p (transformers 4)   12 videoprism-lvt-large   13 pe-av-large (both transformers >= 5.13)
#               14 InternVideo2-CLIP-1B   15 ViCLIP-L-14   16 VLM2Vec-V2.0   17 GVE-7B (these four share a transformers 4 venv)
#               18 LanguageBind_Video_FT (own venv: it pins transformers 4.45)
#               19 clip-vit-base-patch16   20 siglip-base-patch16-512   21 siglip-large-patch16-256   22 siglip-large-patch16-384
#               23 siglip-so400m-patch14-384   (image-text models from the MIEB(Multilingual) Pareto front. They take no video:
#               run only the seven image tasks for them, TASK_INDEX 8-12, 17 and 18, and expect the other tasks to fail)
#
#               24 UME-R1-2B   25 UME-R1-7B   26 OmniEmbed-v0.1   (image, video, text; for the video bench run the 16 video tasks only)
#               27 xclip-base-patch32   28 xclip-base-patch16   29 xclip-large-patch14   (video and text only: run the
#               16 video tasks, TASK_INDEX 0-7, 13-16 and 19-22, and expect the image tasks to fail)
#               30 pe-av-base   31 pe-av-small   (audio, video, text: run the 16 video tasks, as for pe-av-large)
#               32 gemini-embedding-2   (API model: image, video, audio, text, so all 23 tasks; needs GEMINI_API_KEY in <repo>/.env,
#               runs no GPU code, so submit with --gres=gpu:0 and a small concurrency, e.g. sbatch --gres=gpu:0 --array=736-758%4;
#               frames are sampled at 2 fps, at most 32 per clip (Google's limit), so clips over 16 s are sampled more coarsely)
#               33 voyage-multimodal-3.5   (API model: image, video, text, so all 23 tasks; needs VOYAGE_API_KEY in <repo>/.env,
#               runs no GPU code, so submit with --gres=gpu:0 and a small concurrency, e.g. sbatch --gres=gpu:0 --array=759-781%4;
#               frames are sampled at 2 fps, at most 64 per clip, as for the omni models)
#               34 Mistral-Multimodal-Embed-1B   (text, image, video: all 23 tasks, --array=782-804)
#
# usage (from the repository root, so that the venvs and results folder resolve):
#   sbatch scripts/run_cinematic_tasks_slurm.sh                       # everything (782 jobs, 12 at a time)
#   sbatch --array=0-22 scripts/run_cinematic_tasks_slurm.sh          # one model (here Qwen3-VL-Embedding-8B)
#   sbatch --array=23,45,130 scripts/run_cinematic_tasks_slurm.sh     # only some pairs (reruns)
#   RESULTS_DIR=/path/to/results sbatch scripts/run_cinematic_tasks_slurm.sh
#   OVERWRITE_STRATEGY=always sbatch --array=16,37 scripts/run_cinematic_tasks_slurm.sh   # redo pairs whose task changed
#
# GAP_RUNS=2 instead runs the MVEB(video, v1) and MVEB(text, video, v1) tasks that have no result on the results repo's main
# (checked per model): 151 elements, --array=0-150. 0 BidirLM (Panda70M only), 1-25 Cosmos, 26-50 VideoPrism,
# 51-75 InternVideo2, 76-100 ViCLIP, 101-125 GVE-7B, 126-150 LanguageBind_Video_FT (25 tasks each).
# Gap runs (MVEB and MIEB(lite) tasks that the CinematicBench paper needs for its ranking comparison):
#   GAP_RUNS=1 sbatch --array=0-259%12 scripts/run_cinematic_tasks_slurm.sh
# Element index then counts through GAP_TABLE below (model, task list) instead of MODELS x TASKS:
#   0-4 GVE-7B on the 5 MVEB tasks it can take (no audio input: the other 18 need audio)
#   5-55 GVE-7B on MIEB(lite)   56-106 Qwen3-VL-Embedding-8B   107-157 Qwen3-VL-Embedding-2B
#   158-208 VLM2Vec-V2.0   209-259 omni-embed-nemotron-3b      (each block is the 51 MIEB(lite) tasks)
#
# Each model gets its own venv (.venv-cinematic-<model>) built with uv, because the models need different
# transformers versions and extras. The first element for a model builds it; the others wait on a lock.
# Needs on the node: uv, network access to huggingface.co (and github.com for ebind), 1 GPU, and FFmpeg that
# torchcodec can load (FFmpeg 4-9), because the tasks decode video clips.
#
#SBATCH --job-name=mteb-cinematic
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-781%12
#SBATCH --output=slurm-log/slurm-%x-%A_%a.out

set -euo pipefail

# name | key used in the venv folder | extra pip requirements besides the mteb extras | encode batch size
# (video batches are memory heavy: the default of 32 ran LCO-Omni-7B out of memory on an 80 GB GPU;
# the sizes below are first guesses, lower them if a model still runs out of memory)
MODELS=(
    "Qwen/Qwen3-VL-Embedding-8B|qwen3-vl-8b|multimodal-sbert|4"
    "Qwen/Qwen3-VL-Embedding-2B|qwen3-vl-2b|multimodal-sbert|8"
    "LCO-Embedding/LCO-Embedding-Omni-7B|lco-omni-7b|qwen_omni_utils|1"
    "LCO-Embedding/LCO-Embedding-Omni-3B|lco-omni-3b|qwen_omni_utils|1"
    "Haon-Chen/e5-omni-7B|e5-omni-7b|multimodal-sbert|4"
    "encord-team/ebind-full|ebind-full||16"
    "BidirLM/BidirLM-Omni-2.5B-Embedding|bidirlm-omni-2.5b|bidirlm-omni|8"
    "jinaai/jina-embeddings-v5-omni-small|jina-v5-omni-small|peft|8"
    "jinaai/jina-embeddings-v5-omni-nano|jina-v5-omni-nano|peft|8"
    "Haon-Chen/e5-omni-3B|e5-omni-3b|multimodal-sbert|4"
    "nvidia/omni-embed-nemotron-3b|omni-embed-nemotron-3b|omni-embed-nemotron|4"
    # video-native encoders share two venvs: transformers 4 (Cosmos) and transformers >= 5.13 (the other two)
    "nvidia/Cosmos-Embed1-448p|video-tf4|cosmos-embed1|4"
    "google/videoprism-lvt-large-f8r288|video-tf5|videoprism|4"
    "facebook/pe-av-large|video-tf5|videoprism|2"
    # transformers 4 with the remote-code / peft extras. Own venv key (not video-tf4) on purpose: the ready marker
    # includes the extras, so a different extras string on video-tf4 would rebuild it under running Cosmos jobs.
    # Once nothing runs there, Cosmos can move to this key (extras below) to save one venv.
    "OpenGVLab/InternVideo2-CLIP-1B-224p-f8|video-tf4x|cosmos-embed1,viclip,internvideo2,peft|2"
    "OpenGVLab/ViCLIP-L-14-hf|video-tf4x|cosmos-embed1,viclip,internvideo2,peft|16"
    "VLM2Vec/VLM2Vec-V2.0|video-tf4x|cosmos-embed1,viclip,internvideo2,peft|4"
    "Alibaba-NLP/GVE-7B|video-tf4x|cosmos-embed1,viclip,internvideo2,peft|4"
    "LanguageBind/LanguageBind_Video_FT|languagebind|languagebind|16"
    # image-text models from the MIEB Pareto front, one shared venv; image tasks only
    "openai/clip-vit-base-patch16|image-clip|siglip|32"
    "google/siglip-base-patch16-512|image-clip|siglip|32"
    "google/siglip-large-patch16-256|image-clip|siglip|32"
    "google/siglip-large-patch16-384|image-clip|siglip|32"
    "google/siglip-so400m-patch14-384|image-clip|siglip|32"
    # UME-R1 (generates a reasoning trace before embedding, so slow: small batches), OmniEmbed (Qwen2.5-Omni based)
    "zhibinlan/UME-R1-2B|ume-r1|qwen-vl|4"
    "zhibinlan/UME-R1-7B|ume-r1|qwen-vl|2"
    "Tevatron/OmniEmbed-v0.1|omni-embed-v01|multimodal-sbert,peft|2"
    # X-CLIP: plain transformers, so it reuses the transformers 4 venv (same extras string, no rebuild)
    "microsoft/xclip-base-patch32|video-tf4x|cosmos-embed1,viclip,internvideo2,peft|16"
    "microsoft/xclip-base-patch16|video-tf4x|cosmos-embed1,viclip,internvideo2,peft|16"
    "microsoft/xclip-large-patch14|video-tf4x|cosmos-embed1,viclip,internvideo2,peft|8"
    # smaller PE-AV models: same venv and extras as pe-av-large (needs timm in that venv)
    "facebook/pe-av-base|video-tf5|videoprism|4"
    "facebook/pe-av-small|video-tf5|videoprism|4"
    # API model: the extra is the google-genai client; the venv still gets torch (the tasks decode video with it)
    "google/gemini-embedding-2|gemini-embedding-2|google_genai|8"
    # API model: the extra is the voyageai client; the venv still gets torch (the tasks decode video with it)
    "mongodb/voyage-multimodal-3.5|voyage-multimodal-3.5|voyage-multimodal-3-5|8"
    # Mistral Multimodal Embed (Clipstral): text, image and video encoder; the model resizes with cv2 (opencv extra)
    "mistralai/Mistral-Multimodal-Embed-1B|mistral-mm-embed-1b|multimodal-sbert,opencv|8"
)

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

# Tasks of the gap runs (see GAP_TABLE). MVEB tasks GVE-7B can run: those with video and text only, no audio.
MVEB_VIDEO_TEXT_TASKS=(ActivityNetCaptionsT2VRetrieval MSVDT2VRetrieval EgoSchemaVideoCentricQA BreakfastClassification HMDB51ZeroShot)
# mteb.get_benchmark("MIEB(lite)"), 51 tasks
MIEB_LITE_TASKS=(
    Country211 DTD EuroSAT GTSRB OxfordPets PatchCamelyon RESISC45 SUN397 ImageNetDog15Clustering
    TinyImageNetClustering CIFAR100ZeroShot Country211ZeroShot FER2013ZeroShot FGVCAircraftZeroShot
    Food101ZeroShot OxfordPetsZeroShot StanfordCarsZeroShot BLINKIT2IMultiChoice CVBenchCount
    CVBenchRelation CVBenchDepth CVBenchDistance AROCocoOrder AROFlickrOrder AROVisualAttribution
    AROVisualRelation Winoground ImageCoDe STS13VisualSTS STS15VisualSTS VisualSTS17Multilingual
    VisualSTS-b-Multilingual CIRRIT2IRetrieval CUB200I2IRetrieval Fashion200kI2TRetrieval
    HatefulMemesI2TRetrieval InfoSeekIT2TRetrieval NIGHTSI2IRetrieval OVENIT2TRetrieval RP2kI2IRetrieval
    VidoreDocVQARetrieval VidoreInfoVQARetrieval VidoreTabfquadRetrieval VidoreTatdqaRetrieval
    VidoreShiftProjectRetrieval VidoreSyntheticDocQAAIRetrieval VisualNewsI2TRetrieval VQA2IT2TRetrieval
    WebQAT2ITRetrieval WITT2IRetrieval XM3600T2IRetrieval
)
# the 9 MVEB(video) and 19 MVEB(text, video) tasks without duplicates (25)
MVEB_VIDEO_AND_TEXT_VIDEO_TASKS=(
    AVMemeVideoClassification BreakfastClassification HMDB51Classification Kinetics600V MELDVideoClassification
    WorldSenseVideoClassification HumanAnimalCartoonVPairClassification MusicAVQAVPairClassification
    RAVDESSAVVPairClassification AVMemeExamT2VRetrieval ActivityNetCaptionsT2VRetrieval AudioCapsAVT2VRetrieval
    DiDeMoV2TRetrieval MSVDV2TRetrieval Panda70MT2VRetrieval VALOR32KT2VRetrieval VATEXT2VRetrieval
    OmniVideoBenchVideoCentricQA Kinetics700V VGGSoundV RAVDESSVideoClustering Kinetics400ZeroShot MELDVideoZeroShot
    UCF101VideoZeroShotClassification WorldSenseVideoZeroShot
)
BIDIRLM_MISSING_TASKS=(Panda70MT2VRetrieval)
# GAP_RUNS=2: model index | task array
GAP_TABLE_MVEB=(
    "6|BIDIRLM_MISSING_TASKS"
    "11|MVEB_VIDEO_AND_TEXT_VIDEO_TASKS"
    "12|MVEB_VIDEO_AND_TEXT_VIDEO_TASKS"
    "14|MVEB_VIDEO_AND_TEXT_VIDEO_TASKS"
    "15|MVEB_VIDEO_AND_TEXT_VIDEO_TASKS"
    "17|MVEB_VIDEO_AND_TEXT_VIDEO_TASKS"
    "18|MVEB_VIDEO_AND_TEXT_VIDEO_TASKS"
)
# GAP_RUNS=1: model index (MODELS above) | name of the task array
GAP_TABLE=(
    "17|MVEB_VIDEO_TEXT_TASKS"
    "17|MIEB_LITE_TASKS"
    "0|MIEB_LITE_TASKS"
    "1|MIEB_LITE_TASKS"
    "16|MIEB_LITE_TASKS"
    "10|MIEB_LITE_TASKS"
)

# ebind is not on PyPI, so it is installed from the commit its model card was written for.
EBIND_REQUIREMENT="ebind @ git+https://github.com/encord-team/ebind@7909701e9372353ca678b9515f9f61cf87c83c71"

if [[ "${GAP_RUNS:-0}" != "0" ]]; then
    # flat list of (model index, task) over the gap table; the array element picks one entry
    GAP_PAIRS=()
    [[ "${GAP_RUNS}" == "2" ]] && GAP_TABLE=("${GAP_TABLE_MVEB[@]}")
    for entry in "${GAP_TABLE[@]}"; do
        IFS='|' read -r gap_model gap_list <<< "${entry}"
        gap_ref="${gap_list}[@]"
        for gap_task in "${!gap_ref}"; do GAP_PAIRS+=("${gap_model}|${gap_task}"); done
    done
    if (( SLURM_ARRAY_TASK_ID >= ${#GAP_PAIRS[@]} )); then
        echo "array index ${SLURM_ARRAY_TASK_ID} is beyond the ${#GAP_PAIRS[@]} gap runs" >&2
        exit 1
    fi
    IFS='|' read -r MODEL_INDEX TASK <<< "${GAP_PAIRS[${SLURM_ARRAY_TASK_ID}]}"
else
    N_TASKS=${#TASKS[@]}
    MODEL_INDEX=$((SLURM_ARRAY_TASK_ID / N_TASKS))
    TASK_INDEX=$((SLURM_ARRAY_TASK_ID % N_TASKS))
    if (( MODEL_INDEX >= ${#MODELS[@]} )); then
        echo "array index ${SLURM_ARRAY_TASK_ID} is beyond the ${#MODELS[@]} models x ${N_TASKS} tasks" >&2
        exit 1
    fi
    TASK="${TASKS[${TASK_INDEX}]}"
fi

IFS='|' read -r MODEL MODEL_KEY MODEL_EXTRAS MODEL_BATCH <<< "${MODELS[${MODEL_INDEX}]}"
REPO_ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${REPO_ROOT}/.venv-cinematic-${MODEL_KEY}"
RESULTS_DIR="${RESULTS_DIR:-/home/niklas/isaac/results}"
BATCH_SIZE="${BATCH_SIZE:-${MODEL_BATCH}}"   # BATCH_SIZE=2 sbatch ... overrides every model
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# clips read from this local mirror when present (scripts/prefetch_hf_urls.py fills it); HF_URL_MIRROR= (empty) disables it
export HF_URL_MIRROR="${HF_URL_MIRROR-/home/niklas/isaac/hf-url-mirror}"
# HF_TOKEN (and anything else) from <repo>/.env, if present, so dataset downloads are not rate limited
if [[ -f "${REPO_ROOT}/.env" ]]; then set -a; source "${REPO_ROOT}/.env"; set +a; fi

# ── create the model's venv and install deps (once; array elements wait on the lock) ─────
# video and image: the tasks; audio: the collators of every model import torchaudio.
EXTRAS="video,image,audio"
[[ -n "${MODEL_EXTRAS}" ]] && EXTRAS="${EXTRAS},${MODEL_EXTRAS}"
# The default PyPI torch is built for a newer CUDA than the cluster driver (CUDA 12.8), so torch comes first
# from the cu128 wheel index; the later install then finds it already satisfied.
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
# torchcodec comes from the same index: the PyPI build targets CUDA 13 and fails to load (libnvrtc.so.13).
# The index has torchcodec only up to 0.9.1, which is built for torch 2.9, so the four are pinned together.
TORCH_PINS=("torch==2.9.1" "torchvision==0.24.1" "torchaudio==2.9.1" "torchcodec==0.9.1")
# jina-embeddings-v5-omni-nano: its processor rewrites the video placeholder to <image>, which recent
# transformers reject ("tokens in the text but no images were passed", seen on 5.26.0). Its config was saved
# with transformers 5.4.0, so that version is pinned. Part of the ready marker, so the venv is rebuilt.
MODEL_PIN=""
[[ "${MODEL_KEY}" == "jina-v5-omni-nano" ]] && MODEL_PIN="transformers==5.4.0"
READY="${VENV_DIR}/.ready-${EXTRAS//,/-}-${TORCH_INDEX##*/}-torch291${MODEL_PIN:+-${MODEL_PIN//[^A-Za-z0-9.]/}}"
# cuDNN 9.10.2, the one bundled with torch 2.9.1+cu128, has a Conv3d regression for bf16/fp16: a call over 16k
# video patches (the patch embedding of Qwen-style vision towers) took 94 s instead of 2.6 ms on an H100, so
# encoding a video clip took about a minute. The PyTorch 2.9 release notes advise cuDNN >= 9.15; 9.29.0.40 was
# measured here. `--no-deps` because torch pins the old version. Do not run this in a venv that has running jobs.
CUDNN_READY="${VENV_DIR}/.cudnn-ge-9.15"
(
    flock 9
    if [[ ! -f "${READY}" ]]; then
        [[ -d "${VENV_DIR}" ]] || uv venv --python "${VENV_PYTHON:-3.13}" "${VENV_DIR}"
        uv pip install --python "${VENV_DIR}/bin/python" --reinstall \
            --index-url "${TORCH_INDEX}" "${TORCH_PINS[@]}"
        REQUIREMENTS=("${REPO_ROOT}[${EXTRAS}]")
        [[ "${MODEL_KEY}" == "ebind-full" ]] && REQUIREMENTS+=("${EBIND_REQUIREMENT}")
        [[ -n "${MODEL_PIN}" ]] && REQUIREMENTS+=("${MODEL_PIN}")
        uv pip install --python "${VENV_DIR}/bin/python" "${REQUIREMENTS[@]}"
        # With a pinned (older) transformers, nothing needs the `kernels` package, and its newest release breaks
        # transformers' import ("Either a revision or a version must be specified"): remove it.
        [[ -n "${MODEL_PIN}" ]] && { uv pip uninstall --python "${VENV_DIR}/bin/python" kernels || true; }
        rm -f "${CUDNN_READY}"   # the torch install above brought back its own, slow cuDNN
        touch "${READY}"
    fi
    if [[ ! -f "${CUDNN_READY}" ]]; then
        uv pip install --python "${VENV_DIR}/bin/python" --no-deps "nvidia-cudnn-cu12>=9.15"
        touch "${CUDNN_READY}"
    fi
) 9>"${REPO_ROOT}/.venv-cinematic-${MODEL_KEY}.lock"

# ── run ───────────────────────────────────────────────────────────────────────
mkdir -p "${RESULTS_DIR}"

# The venv holds a copy of mteb from the day it was built; put the checkout first on the path so that
# every run uses the current task code (a `git pull` is then enough, no venv rebuild).
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

echo "Element ${SLURM_ARRAY_TASK_ID}: ${TASK} on ${MODEL} (cuda), node $(hostname), results in ${RESULTS_DIR}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# NUM_PROC is the number of DataLoader workers. Workers hand their batches to the main process through /dev/shm,
# which is 16 GB per node and shared by every job on it: with 4 workers, models that pass full-size frames
# (LCO, e5-omni, ebind, BidirLM, jina, nano) killed workers with "Bus error". Raise it with NUM_PROC=4 sbatch ...
# only for models that resize frames in their collator (the Qwen3-VL ones).
"${VENV_DIR}/bin/python" "${REPO_ROOT}/scripts/mteb_run_mirrored.py" run \
    -m "${MODEL}" \
    -t "${TASK}" \
    --device cuda \
    --batch_size "${BATCH_SIZE}" \
    --num_proc "${NUM_PROC:-1}" \
    --overwrite-strategy "${OVERWRITE_STRATEGY:-only-missing}" \
    --output_folder "${RESULTS_DIR}"
