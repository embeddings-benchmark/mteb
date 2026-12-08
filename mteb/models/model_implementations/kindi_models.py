from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

from .e5_models import ME5_TRAINING_DATA, model_prompts
from .nvidia_models import nemotron_3_embed_training_datasets

KINDI_EMBEDDING_CITATION = """
@misc{kindi-embedding-nano,
  title  = {kindi-embedding-nano: a small Arabic embedding model},
  author = {Kindi},
  year   = {2026},
  url    = {https://huggingface.co/Kindi-Lab/kindi-embedding-nano}
}
"""

_KINDI_NANO_FINETUNE_DATA = {
    "MSMARCO",
    "MSMARCOHardNegatives",
    "NanoMSMARCORetrieval",
    "NQ",
    "NQHardNegatives",
    "NanoNQRetrieval",
    "WebFAQRetrieval",
    "MrTidyRetrieval",
    "MIRACLRetrieval",
    "MIRACLRetrievalHardNegatives",
    "XQuADRetrieval",
}

_KINDI_NANO_TRAINING_DATA = (
    _KINDI_NANO_FINETUNE_DATA | ME5_TRAINING_DATA | nemotron_3_embed_training_datasets
)

kindi_embedding_nano = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs=dict(
        model_prompts=model_prompts,
    ),
    name="Kindi-Lab/kindi-embedding-nano",
    model_type=["dense"],
    languages=["ara-Arab", "eng-Latn"],
    open_weights=True,
    revision="8e2f868ee54403b8b8be8e5832560f2d036d986d",
    release_date="2026-12-07",
    n_parameters=60_039_552,
    n_embedding_parameters=38_400_000,
    memory_usage_mb=229,
    embed_dim=384,
    license="cc-by-nc-4.0",
    max_tokens=512,
    reference="https://huggingface.co/Kindi-Lab/kindi-embedding-nano",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "ONNX", "safetensors"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    adapted_from="intfloat/multilingual-e5-small",
    training_datasets=_KINDI_NANO_TRAINING_DATA,
    citation=KINDI_EMBEDDING_CITATION,
)
