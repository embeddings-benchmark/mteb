"""Standard Sentence Transformers registration for the fixed image encoder."""

from functools import partial

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

presonance_generalist_vision_v1 = ModelMeta(
    loader=partial(SentenceTransformerEncoderWrapper, trust_remote_code=True),
    extra_requirements_groups=["presonance-metric-vision", "sentence-transformers-v6"],
    name="saa938/presonance-generalist-vision-v1",
    revision="ad040946d3379ec80c9204408a9b141673a4fab6",
    release_date="2026-11-23",
    languages=["eng-Latn"],
    n_parameters=5_191_066_368,
    memory_usage_mb=19802,
    max_tokens=None,
    embed_dim=4352,
    # Custom noncommercial code terms; upstream checkpoint terms also apply.
    license="https://huggingface.co/saa938/presonance-generalist-vision-v1/blob/main/LICENSE",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-generalist-vision-v1",
    similarity_fn_name=ScoringFunction.DOT_PRODUCT,
    use_instructions=False,
    training_datasets={
        "FER2013",
        "Caltech101",
        "OxfordPets",
        "OxfordFlowersClassification",
        "DTD",
        "CIFAR10",
        "STL10",
        "EuroSAT",
        "GTSRB",
    },
    modalities=["image"],
    model_type=["dense"],
)
