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
    # Non-MTEB training corpora: GooAQ, PAQ, S2ORC abstract-citation pairs,
    # WikiAnswers duplicate questions, All-NLI, AGNews, TriviaQA, SQuAD.
    # Distilled from cross-encoder/ettin-reranker-400m-v1, mixedbread-ai/mxbai-rerank-large-v1,
    # Alibaba-NLP/gte-reranker-modernbert-base, and mixedbread-ai/mxbai-rerank-base-v1.
}

_CARPCHOI_ETTIN_COMMON = dict(
    loader=CrossEncoderWrapper,
    loader_kwargs=dict(max_length=1024),
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    release_date="2026-12-29",
    max_tokens=1024,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=_CARPCHOI_ETTIN_RERANKER_TRAINING_DATA,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    contacts=["carpcai"],
)

carpchoi_ettin_reranker_32m = ModelMeta(
    **_CARPCHOI_ETTIN_COMMON,
    name="CarpChoi/ettin-reranker-32m",
    revision="ea40fea01fb75f5dc16dc8341fff3c50a6d41d6b",
    n_parameters=32_031_361,
    n_embedding_parameters=19_341_312,
    memory_usage_mb=122,
    adapted_from="jhu-clsp/ettin-encoder-32m",
    reference="https://huggingface.co/CarpChoi/ettin-reranker-32m",
)

carpchoi_ettin_reranker_68m = ModelMeta(
    **_CARPCHOI_ETTIN_COMMON,
    name="CarpChoi/ettin-reranker-68m",
    revision="be25e5143513fb3b751b7f3a9705ac4a287cedd9",
    n_parameters=68_407_809,
    n_embedding_parameters=25_788_416,
    memory_usage_mb=261,
    adapted_from="jhu-clsp/ettin-encoder-68m",
    reference="https://huggingface.co/CarpChoi/ettin-reranker-68m",
)
