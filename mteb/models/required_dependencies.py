"""Versions of mteb's own dependencies (`transformers`, `sentence-transformers`, `torch`) that extras need.

They are not in `pyproject.toml`, so `uv.lock` doesn't have to resolve them against each other. Each key is an extra in
`pyproject.toml` (empty if it has no other packages). A model lists it in `extra_requirements_groups`, and `load_model`
checks its versions. When the package is built, `scripts/tools/build_package.py` adds each entry to its extra, so
`pip install mteb[<name>]` installs them.

The build reads this file without installing mteb, so it must not import anything.
"""

REQUIRED_DEPENDENCIES: dict[str, list[str]] = {
    "arctic-embed-m-v2": [
        "transformers<5.0.0"
    ],  # remote code (GTE) needs transformers<5
    "colnanovdr": ["sentence-transformers>=6.0.0", "transformers>=5.0.0"],
    "colqwen3": ["transformers>=4.57.0"],
    "colvec1_1": ["transformers>=5.14.1,<6.0.0"],
    "cosmos-embed1": ["transformers<5"],  # remote code needs transformers<5
    # https://github.com/embeddings-benchmark/mteb/issues/1647; its tokenizers 0.19 cannot build for Python 3.15
    "e5-v": ["transformers<=4.44.2; python_version < '3.15'"],
    # versions the model card was tested with
    "embedding-nandi": ["sentence-transformers>=6.1.0", "transformers>=5.20.2"],
    "embeddinggemma": ["transformers>=4.56.0"],
    "gme": ["transformers<4.52.0"],
    # Gemma 4 E2B + sentence-transformers v6 custom module
    "hyper3-embed": ["sentence-transformers>=6.1.0", "transformers>=5.17.0,<6.0.0"],
    # sentence-transformers>=5.4 passes cache_dir twice into the remote custom_st.py
    "jina": ["sentence-transformers>=3.1.0,<5.4.0", "transformers<5.0.0"],
    "llama-embed-nemotron": ["transformers==4.51.0"],
    "llama-nemotron-colembed-vl": ["transformers[torch]==4.49.0"],
    "llama-nemotron-embed-vl-1b-v2": ["transformers[torch]>=4.56.0"],
    "moca": [
        "transformers>=4.49.0,<4.53"
    ],  # needs transformers with _update_causal_mask
    "modernbert": ["transformers>=4.48.0"],
    "multimodal-sbert": ["sentence-transformers>=5.4.0", "transformers>=5.3.0"],
    # PyTorch #187684 fixes SDPA mask-offset overflow for large image batches
    "nemotron-3-5-vl": [
        "torch>=2.13.0",
        "sentence-transformers>=6.1.0",
        "transformers[torch]>=5.12.1,<5.17.0",
    ],
    "nemotron-3-embed": ["sentence-transformers>=5.4.1", "transformers[torch]>=5.2.0"],
    "nemotron-colembed-vl-v2": ["transformers[torch]==5.0.0"],
    "nemotron-rerank": ["transformers==4.47.1"],
    "neomme": ["transformers>=5.17.0,<6.0.0"],  # native NeoMME classes
    # NV-Embed needs sentence-transformers==2.7.0, which mteb (sentence-transformers>=3.0.0) cannot install;
    # transformers 4.42.4 needs numpy<2, which has no Python 3.15 wheels
    "nvembed": ["transformers==4.42.4; python_version < '3.15'"],
    # transformers>=5.21 routes inputs through Qwen2_5OmniThinkerModel, which the remote code replaces with a
    # text-only model
    "omni-embed-nemotron": [
        "sentence-transformers>=5.4.0",
        "transformers>=5.3.0,<5.21.0",
    ],
    "omniretriever": ["transformers>=4.51.0,<4.52.0"],
    # transformers<5.15 carries rotary offsets from an image batch into the next text-only batch
    "openembed": ["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
    "pplx-embed-v2": ["sentence-transformers>=6.0.0", "transformers>=5.4.0"],
    "qwen-vl": ["transformers>=4.57.0"],
    "sparse-encoder": ["sentence-transformers>=5.0.0"],
    "uembed": ["transformers>=5.4.0,<6.0.0"],
    "videoprism": ["transformers>=5.13.0"],  # first release with VideoPrism
    "wemm": ["transformers>=5.2.0", "sentence-transformers>=5.7.0"],
}

# Extras merged into another one, which is empty in `pyproject.toml`: the build gives them that extra's packages again.
MERGED_EXTRAS: dict[str, str] = {
    "arctic-embed-m-v2": "xformers",
    "dasheng": "einops",
    "eager_embed": "qwen-vl-utils",
    "jina": "einops",
    "llama-nemotron-colembed-vl": "nemotron-vl",
    "llama-nemotron-embed-vl-1b-v2": "nemotron-vl",
    "multimodal-sbert": "qwen-vl-utils",
    "nemotron-colembed-vl-v2": "nemotron-vl",
    "nomic": "einops",
    "omniretriever": "peft",
    "qwen-vl": "qwen-vl-utils",
    "seamless-m4t": "sentencepiece",
    "siglip": "sentencepiece",
    "speecht5": "sentencepiece",
    "tipsv2": "sentencepiece",
    "uembed": "qwen-vl-utils",
    "voyage_v": "voyageai",
}
