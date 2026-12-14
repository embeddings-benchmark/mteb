"""Hindsight AI embedding and reranking models (https://github.com/vectorize-io/hindsight)."""

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    CrossEncoderWrapper,
    SentenceTransformerEncoderWrapper,
)

_HINDSIGHT_LANGUAGES = [
    "eng-Latn",
    "spa-Latn",
    "fra-Latn",
    "deu-Latn",
    "por-Latn",
    "jpn-Jpan",
    "kor-Hang",
    "zho-Hans",
    "zho-Hant",
]

hs_embed_1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="hindsight-ai/hs-embed-1",
    revision="241c31fa81801ed1fedc5370a008b89d8ccba025",
    release_date="2026-11-02",
    languages=_HINDSIGHT_LANGUAGES,
    n_parameters=111_728_256,
    n_embedding_parameters=98_304_000,
    memory_usage_mb=213,
    max_tokens=8192,
    embed_dim=[64, 128, 256, 384],
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "ONNX", "safetensors"],
    reference="https://huggingface.co/hindsight-ai/hs-embed-1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=set(),  # fine-tuning data not disclosed
    adapted_from="hotchpotch/bekko-embedding-v1-a25m",
    modalities=["text"],
    model_type=["dense"],
)

hs_rerank_1 = ModelMeta(
    loader=CrossEncoderWrapper,
    name="hindsight-ai/hs-rerank-1",
    revision="6bc7caf42bfcd5873ed76309cd0785cb1f550f51",
    release_date="2026-11-02",
    languages=_HINDSIGHT_LANGUAGES,
    n_parameters=113_794_177,
    n_embedding_parameters=98_304_000,
    memory_usage_mb=217,
    max_tokens=8192,
    embed_dim=None,
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "ONNX", "safetensors"],
    reference="https://huggingface.co/hindsight-ai/hs-rerank-1",
    similarity_fn_name=None,
    use_instructions=False,
    training_datasets=set(),  # fine-tuning data not disclosed
    adapted_from="jhu-clsp/mmBERT-small",
    modalities=["text"],
    model_type=["cross-encoder"],
)
