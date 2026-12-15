from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

sv_embed_saga_v2 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="naiss-se/sv-embed-saga-v2",
    model_type=["dense"],
    languages=["swe-Latn", "dan-Latn", "nob-Latn", "eng-Latn"],
    open_weights=True,
    revision="fed85bd79988576566b7a2ecc03ee641f0f5d72a",
    release_date="2026-12-05",
    n_parameters=394_781_696,
    n_embedding_parameters=51_576_832,
    memory_usage_mb=753,
    embed_dim=1024,
    license="apache-2.0",
    max_tokens=8192,
    reference="https://huggingface.co/naiss-se/sv-embed-saga-v2",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=False,
    adapted_from="answerdotai/ModernBERT-large",
    superseded_by=None,
    training_datasets=set(),
    public_training_code=None,
    public_training_data=None,
    modalities=["text"],
)
