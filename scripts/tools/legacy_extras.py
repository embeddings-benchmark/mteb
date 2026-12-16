"""Old model-specific extras of `mteb`, kept only for backward compatibility. FROZEN: do not add or change entries.

They let an existing `pip install mteb[nvembed]` install the same packages as before. Models must not use them: a model
lists library extras (`einops`) and versions (`transformers==4.42.4`) in `ModelMeta.extra_requirements_groups`.

They are empty in `pyproject.toml`, as resolving all of them against each other makes `uv.lock` ~100 MB. The release
workflow runs this script, which fills them in by rewriting `pyproject.toml` in place, before it builds the package.
"""

from __future__ import annotations

import json
from pathlib import Path

LEGACY_EXTRAS: dict[str, list[str]] = {
    "arctic-embed-m-v2": ["xformers>=0.0.29", "transformers<5.0.0"],
    "colnanovdr": ["sentence-transformers>=6.0.0", "transformers>=5.0.0"],
    "colqwen3": ["transformers>=4.57.0", "torchvision>=0.22.1"],
    "colvec1_1": ["transformers>=5.14.1,<6.0.0"],
    "cosmos-embed1": ["transformers<5", "einops>=0.8.0", "torchvision>=0.16.0"],
    "dasheng": ["einops>=0.8.0"],
    "e5-v": ["transformers<=4.44.2; python_version < '3.15'"],
    "eager_embed": ["qwen_vl_utils>=0.0.14"],
    "embedding-nandi": ["sentence-transformers>=6.1.0", "transformers>=5.20.2"],
    "embeddinggemma": ["transformers>=4.56.0"],
    "gme": ["transformers<4.52.0"],
    "hyper3-embed": ["sentence-transformers>=6.1.0", "transformers>=5.17.0,<6.0.0"],
    "jina": [
        "einops>=0.8.0",
        "sentence-transformers>=3.1.0,<5.4.0",
        "transformers<5.0.0",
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
    "moca": ["transformers>=4.49.0,<4.53"],
    "modernbert": ["transformers>=4.48.0"],
    "multimodal-sbert": [
        "sentence-transformers>=5.4.0",
        "transformers>=5.3.0",
        "qwen-vl-utils>=0.0.14",
    ],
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
    "nomic": ["einops>=0.8.1"],
    "nvembed": ["transformers==4.42.4; python_version < '3.15'"],
    "omni-embed-nemotron": [
        "sentence-transformers>=5.4.0",
        "transformers>=5.3.0,<5.21.0",
    ],
    "omniretriever": ["peft>=0.11.0", "transformers>=4.51.0,<4.52.0"],
    "openembed": ["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
    "pplx-embed-v2": ["sentence-transformers>=6.0.0", "transformers>=5.4.0"],
    "qwen-vl": ["transformers>=4.57.0", "qwen-vl-utils>=0.0.14"],
    "seamless-m4t": ["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
    "siglip": ["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
    "sparse-encoder": ["sentence-transformers>=5.0.0"],
    "speecht5": ["sentencepiece>=0.2.0"],
    "tipsv2": ["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
    "uembed": ["transformers>=5.4.0,<6.0.0", "qwen-vl-utils>=0.0.14"],
    "videoprism": ["transformers>=5.13.0"],
    "voyage_v": ["voyageai>0.3.0,<2.0.0; python_version < '3.15'", "tenacity>9.0.0"],
    "wemm": [
        "transformers>=5.2.0",
        "sentence-transformers>=5.7.0",
        "qwen-vl-utils>=0.0.14",
        "accelerate>=1.1.0",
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
