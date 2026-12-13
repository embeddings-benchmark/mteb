"""thai-embed static Thai embeddings (sentence-transformers StaticEmbedding)."""

from mteb.models.model_implementations.codefuse_models import (
    f2llmv2_training_datasets,
)
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

thai_embed_static_512 = ModelMeta(
    name="JonusNattapong/thai-embed-static-512",
    revision="d5f5729e5c667fc535d9ca36967307f0d46bef62",
    loader=SentenceTransformerEncoderWrapper,
    languages=["tha-Thai"],
    release_date="2026-12-11",
    n_parameters=323_108_864,
    n_embedding_parameters=323_108_864,
    memory_usage_mb=977,
    max_tokens=float("inf"),
    embed_dim=512,
    license="cc-by-sa-4.0",
    open_weights=True,
    public_training_code=(
        "https://github.com/dek1billiontoken/thai-embed-rs/"
        "tree/9868c5a0c2531e988441637e154adfa525c0796e/scripts"
    ),
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors"],
    reference="https://huggingface.co/JonusNattapong/thai-embed-static-512",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    # Distilled from codefuse-ai/F2LLM-v2-330M, so its training data counts too,
    # plus the train splits of MIRACL, Mr. TyDi, MLDR and WebFAQ used for the
    # contrastive pairs (evaluation texts filtered out).
    training_datasets=f2llmv2_training_datasets
    | {
        "MIRACLRetrieval",
        "MIRACLRetrievalHardNegatives",
        "MIRACLReranking",
        "MrTidyRetrieval",
        "MultiLongDocRetrieval",
        "MultiLongDocReranking",
        "WebFAQRetrieval",
    },
    adapted_from=None,
    superseded_by=None,
    modalities=["text"],
    model_type=["dense"],
    citation=None,
    contacts=["JonusNattapong"],
)
