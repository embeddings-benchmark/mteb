from __future__ import annotations

from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import CrossEncoderWrapper

_CARPCHOI_ETTIN_RERANKER_TRAINING_DATA = {
    "ArXivHierarchicalClusteringP2P",
    "ArXivHierarchicalClusteringS2S",
    "COIRCodeSearchNetRetrieval",
    "CodeSearchNetCCRetrieval",
    "CodeSearchNetRetrieval",
    "HotpotQA",
    "HotpotQAHardNegatives.v2",
    "MSMARCO",
    "MSMARCOHardNegatives",
    "NQ",
    "NQHardNegatives",
    "NanoHotpotQARetrieval",
    "NanoMSMARCORetrieval",
    "NanoNQRetrieval",
    "RedditClustering.v2",
    "RedditClusteringP2P.v2",
    # Non-MTEB training corpora: GooAQ, PAQ, S2ORC title/abstract-citation pairs,
    # StackExchange & WikiAnswers duplicate questions (strictly decontaminated),
    # Wikipedia Sections, All-NLI, AGNews, TriviaQA, SQuAD.
    # Distilled from cross-encoder/ettin-reranker-400m-v1, mixedbread-ai/mxbai-rerank-large-v1,
    # Alibaba-NLP/gte-reranker-modernbert-base, and ibm-granite/granite-embedding-small-english-r2.
}

_CARPCHOI_ETTIN_COMMON = dict(
    loader=CrossEncoderWrapper,
    loader_kwargs=dict(max_length=1024),
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    release_date="2026-12-30",
    max_tokens=4096,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=_CARPCHOI_ETTIN_RERANKER_TRAINING_DATA,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "safetensors",
        "ONNX",
    ],
    contacts=["carpcai"],
)

carpchoi_ettin_reranker_32m = ModelMeta(
    **_CARPCHOI_ETTIN_COMMON,
    name="CarpChoi/ettin-reranker-32m",
    revision="68382e97876789d0c78fd24f1c606039994d26dd",
    n_parameters=32_031_361,
    n_embedding_parameters=19_341_312,
    memory_usage_mb=61,
    adapted_from="jhu-clsp/ettin-encoder-32m",
    reference="https://huggingface.co/CarpChoi/ettin-reranker-32m",
)

carpchoi_ettin_reranker_68m = ModelMeta(
    **_CARPCHOI_ETTIN_COMMON,
    name="CarpChoi/ettin-reranker-68m",
    revision="bd7d3678166232f368dd7d0057b9a3a1363cf301",
    n_parameters=68_407_809,
    n_embedding_parameters=25_788_416,
    memory_usage_mb=130,
    adapted_from="jhu-clsp/ettin-encoder-68m",
    reference="https://huggingface.co/CarpChoi/ettin-reranker-68m",
)
