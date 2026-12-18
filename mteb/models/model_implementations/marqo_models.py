from mteb.models.model_implementations.openclip_models import openclip_loader
from mteb.models.model_meta import ModelMeta, ScoringFunction

marqo_fashion_siglip = ModelMeta(
    loader=openclip_loader,
    name="Marqo/marqo-fashionSigLIP",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="c56244cc94f92419e8369fa71efdaf403b124ce8",
    release_date="2024-08-09",
    modalities=["image", "text"],
    n_parameters=203155970,
    n_embedding_parameters=24576000,
    memory_usage_mb=775,
    max_tokens=64,
    embed_dim=768,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "ONNX", "safetensors"],
    reference="https://huggingface.co/Marqo/marqo-fashionSigLIP",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    adapted_from="google/siglip-base-patch16-224",
    extra_requirements_groups=["open_clip_torch>=2.31.0,<5"],
)
