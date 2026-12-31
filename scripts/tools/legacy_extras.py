"""Old extras of `mteb` for models, kept only for backward compatibility. FROZEN: do not add or change entries.

They let an existing `pip install mteb[nvembed]` install the same packages as before. Models must not use them: a model
lists its packages in `ModelMeta.extra_requirements_groups`, e.g. `["transformers==4.51.0"]`.

They are empty in `pyproject.toml`, because they conflict with each other, which made `uv.lock` ~100 MB. The release
workflow runs this script, which fills them in by rewriting `pyproject.toml` in place, before it builds the package.
"""

from __future__ import annotations

import json
from pathlib import Path

LEGACY_EXTRAS: dict[str, list[str]] = {
    "arctic-embed-m-v2": ["xformers>=0.0.29", "transformers<5.0.0"],
    "ark": ["volcengine-python-sdk[ark]==3.0.2", "tiktoken>=0.8.0"],
    "audio-flamingo-3": ["accelerate>=0.26.0"],
    "av": ["av>=17.0.0"],
    "bidirlm-omni": ["librosa>=0.10.0"],
    # the BLIP-2 models load through transformers, and salesforce-lavis>=1.0.2 needs transformers<4.27
    "blip2": [],
    "boto3": ["boto3>=1.34.0"],
    "chopper": ["chopper-rag>=0.1.10,<0.2.0"],
    "clap2": ["open_clip_torch>=4.2.1,<5", "torchaudio"],
    "cohere": ["cohere==5.14.0"],
    "colnanovdr": ["sentence-transformers>=6.0.0", "transformers>=5.0.0"],
    "colpali_engine": ["colpali_engine>=0.3.12; python_version < '3.15'"],
    "colqwen3": ["transformers>=4.57.0", "torchvision>=0.22.1"],
    "colvec1_1": ["transformers>=5.14.1,<6.0.0"],
    "cosmos-embed1": ["transformers<5", "einops>=0.8.0", "torchvision>=0.16.0"],
    "dasheng": ["einops>=0.8.0"],
    "e5-v": ["transformers<=4.44.2; python_version < '3.15'"],
    "eager_embed": ["qwen_vl_utils>=0.0.14"],
    "embedding-nandi": ["sentence-transformers>=6.1.0", "transformers>=5.20.2"],
    "embeddinggemma": ["transformers>=4.56.0"],
    "evie": [
        "colpali_engine>=0.3.18; python_version < '3.15'",
        "transformers>=5.13.1,<6.0.0",
        "torchvision>=0.22.1",
    ],
    "flagembedding": ["FlagEmbedding==1.3.4; python_version < '3.15'"],
    "flash_attention": ["flash-attn>=2.6.3"],
    "fusion-embedding": [
        "librosa>=0.10.0",
        "soundfile>=0.13.1",
        "torchvision>=0.22.1",
        "pillow>=10.0.1",
        "accelerate>=0.26.0",
    ],
    "gme": ["transformers<4.52.0"],
    "google_genai": ["google-genai>=1.72.0"],
    "gritlm": ["gritlm>=1.0.2"],
    "hyper3-embed": ["sentence-transformers>=6.1.0", "transformers>=5.17.0,<6.0.0"],
    "imagebind": [
        "imagebind-unofficial>=0.1.0",
        "soundfile>=0.13.1",
        "einops>=0.8.0",
        "setuptools<81",
    ],
    "internvideo2": [
        "peft>=0.13.0",
        "timm>=1.0.9",
        "einops>=0.8.0",
        "sentencepiece>=0.2.0",
        "protobuf>=3.0.0",
        "transformers<5",
        "open_clip_torch>=2.24.0",
        "torchaudio>=2.0.0",
    ],
    "jina": [
        "einops>=0.8.0",
        "sentence-transformers>=3.1.0,<5.4.0",
        "transformers<5.0.0",
    ],
    "jina-clip": [
        "peft>=0.15.2",
        "einops>=0.8.0",
        "transformers>=4.52.0,<5.0.0",
        "torchvision>=0.22.1",
        "timm>=1.0.15,<1.1.0",
    ],
    "jina-v4": [
        "peft>=0.15.2,<0.21.0",
        "transformers>=4.52.0,<5.0.0",
        "torchvision>=0.22.1",
    ],
    "languagebind": [
        "languagebind[video,audio]==0.1.0; python_version < '3.15'",
        "transformers>=4.40.0,<4.46; python_version < '3.15'",
        "torchcodec>=0.1.0 ; sys_platform == 'linux'",
        "librosa>=0.10.0",
        "datasets>=3.3.0,<5.0.0",
    ],
    "llama-embed-nemotron": ["transformers==4.51.0"],
    "llama-nemotron-colembed-vl": [
        "transformers[torch]==4.49.0",
        "torchvision>=0.22.0",
        "flash-attn>=2.6.3",
        "accelerate",
    ],
    "llama-nemotron-embed-vl-1b-v2": [
        "transformers[torch]>=4.56.0",
        "torchvision>=0.22.0",
        "flash-attn>=2.6.3",
        "accelerate",
    ],
    "llm2vec": ["llm2vec>=0.2.3,<0.3.0; python_version < '3.15'"],
    "microsoft": [
        "azure-data-ai>=1.1.0b1",
        "azure-identity>=1.17.0",
        "azure-storage-blob>=12.20.0",
        "pillow>=10.0.1",
    ],
    "moca": ["transformers>=4.49.0,<4.53"],
    "model2vec": ["model2vec>=0.3.0"],
    "modernbert": ["transformers>=4.48.0"],
    "msclap": ["msclap>=1.3.4; python_version < '3.15'", "soundfile>=0.13.1"],
    "multimodal-sbert": [
        "sentence-transformers>=5.4.0",
        "transformers>=5.3.0",
        "qwen-vl-utils>=0.0.14",
    ],
    "muq": ["muq==0.1.0"],
    "nemotron-3-5-vl": [
        "torch>=2.13.0",
        "sentence-transformers>=6.1.0",
        "transformers[torch]>=5.12.1,<5.17.0",
        "torchvision>=0.22.0",
        "accelerate>=0.26.0",
    ],
    "nemotron-3-embed": ["sentence-transformers>=5.4.1", "transformers[torch]>=5.2.0"],
    "nemotron-colembed-vl-v2": [
        "transformers[torch]==5.0.0",
        "torchvision>=0.22.0",
        "flash-attn>=2.6.3",
        "accelerate",
    ],
    "nemotron-rerank": ["transformers==4.47.1"],
    "neomme": ["transformers>=5.17.0,<6.0.0"],
    "netraembed": [
        "colpali_engine>=0.3.18; python_version < '3.15'",
        "transformers>=5.20.2,<6.0.0",
    ],
    "nomic": ["einops>=0.8.1"],
    "nvembed": ["transformers==4.42.4; python_version < '3.15'"],
    "octen": ["octen>=0.4.0"],
    "omni-embed-nemotron": [
        "sentence-transformers>=5.4.0",
        "transformers>=5.3.0,<5.21.0",
    ],
    "omniretriever": ["peft>=0.11.0", "transformers>=4.51.0,<4.52.0"],
    "open_clip_torch": ["open_clip_torch>=2.31.0,<5"],
    "openai": ["openai>=1.41.0", "tiktoken>=0.8.0"],
    "opencv": ["opencv-python-headless"],
    "openembed": ["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
    "peft": ["peft>=0.11.0"],
    "pplx-embed-v2": ["sentence-transformers>=6.0.0", "transformers>=5.4.0"],
    "presonance-metric-vision": ["timm==1.0.22"],
    "ps3": ["ps3-torch>=0.1.3", "timm==1.0.15", "torchvision>=0.22.1"],
    "pylate": ["pylate>=1.3.1; python_version < '3.15'"],
    "qwen-vl": ["transformers>=4.57.0", "qwen-vl-utils>=0.0.14"],
    "qwen_omni_utils": ["qwen_omni_utils"],
    "radio": ["timm>=1.0.15,<1.1.0", "einops>=0.8.0", "transformers>=4.57.0,<5.0.0"],
    "sauerkrautlm-colpali": [
        "sauerkrautlm-colpali>=0.1.0; python_full_version < '3.14'"
    ],
    "seamless-m4t": ["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
    "sentence-transformers-v6": ["sentence-transformers>=6"],
    "siglip": ["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
    "sparse-encoder": ["sentence-transformers>=5.0.0"],
    "speechbrain": ["speechbrain>=0.5.12"],
    "speecht5": ["sentencepiece>=0.2.0"],
    "static-experts": ["tiktoken>=0.8.0"],
    "timm": ["timm>=1.0.18,<1.1.0"],
    "tipsv2": ["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
    "topk-embed": [
        "sentence-transformers>=6.0.1",
        "transformers>=5.9.0,<5.13.0",
        "flash-linear-attention>=0.5.1",
        "kernels>=0.14.1,<0.15",
    ],
    "torch-vggish-yamnet": ["torch-vggish-yamnet==0.2.1"],
    "transformers-v4": ["transformers<5"],
    "transformers-v5": ["transformers>=5"],
    "uembed": ["transformers>=5.4.0,<6.0.0", "qwen-vl-utils>=0.0.14"],
    "vertexai": ["google-cloud-aiplatform==1.71.1"],
    "viclip": [
        "einops>=0.8.0",
        "timm>=1.0.15,<1.1.0",
        "ftfy>=6.0",
        "regex",
        "fvcore",
        "setuptools<81",
        "transformers<5",
    ],
    "videoprism": ["transformers>=5.13.0"],
    "visrag-ret": [
        "transformers>=4.49.0,<4.53",
        "timm>=1.0.15,<1.1.0",
        "torchvision>=0.16.0",
        "sentencepiece>=0.1.99",
        "accelerate>=0.26.0",
    ],
    # used by VllmWrapper instead of a model, so it can be updated
    "vllm": ["vllm>=0.11.1; python_version < '3.15'"],
    "voyage_v": ["voyageai>0.3.0,<2.0.0; python_version < '3.15'", "tenacity>9.0.0"],
    "voyageai": ["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
    "wav2clip": ["wav2clip==0.1.0", "accelerate>=0.26.0"],
    "wemm": [
        "transformers>=5.2.0",
        "sentence-transformers>=5.7.0",
        "qwen-vl-utils>=0.0.14",
        "accelerate>=1.1.0",
    ],
    "xformers": ["xformers>=0.0.29"],
    "youtu": [
        "tencentcloud-sdk-python-common>=3.0.1454",
        "tencentcloud-sdk-python-lkeap>=3.0.1451",
    ],
}


def filled_pyproject(pyproject: str) -> str:
    """Return `pyproject.toml` as it is published, with the legacy extras filled in."""
    for name, requirements in LEGACY_EXTRAS.items():
        empty = f"\n{name} = []\n"
        if pyproject.count(empty) != 1:
            raise ValueError(f"expected one line `{name} = []` in pyproject.toml")
        pyproject = pyproject.replace(empty, f"\n{name} = {json.dumps(requirements)}\n")
    return pyproject


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[2] / "pyproject.toml"
    path.write_text(
        filled_pyproject(path.read_text(encoding="utf-8")), encoding="utf-8"
    )
