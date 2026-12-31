from __future__ import annotations

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

polaris_embed_base_en_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="Qdrant/polaris-embed-base-en-v1",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="ee6b9d527f5585f8bdd59ab92ae77847be84c496",
    release_date="2026-12-21",
    n_parameters=149014272,
    n_embedding_parameters=38682624,
    memory_usage_mb=568,
    embed_dim=[256, 512, 768],
    license="apache-2.0",
    max_tokens=8192,
    reference="https://huggingface.co/Qdrant/polaris-embed-base-en-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "ONNX", "safetensors"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    adapted_from="Alibaba-NLP/gte-modernbert-base",
    # Added to the training datasets inherited from adapted_from. Together, they
    # cover the MTEB overlap of the parent model, our fine-tuning, and the
    # declared data of the distillation teachers.
    training_datasets={
        "QuoraRetrieval",
        "ESCIReranking",
        "CodeSearchNet",
        "T2Reranking",
    },
)
