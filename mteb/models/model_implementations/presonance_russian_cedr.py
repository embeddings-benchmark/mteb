from mteb.models import ModelMeta, SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

presonance_russian_cedr_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={},
    name="saa938/presonance-russian-cedr-v1",
    revision="f756783cef1026f14e76478cc018c3f0cc72bb2f",
    release_date="2026-12-17",
    languages=["rus-Cyrl"],
    n_parameters=128_348_933,
    n_embedding_parameters=42_303_744,
    memory_usage_mb=490,
    max_tokens=512,
    embed_dim=5,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/CEDRClassification",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-russian-cedr-v1",
    similarity_fn_name="cosine",
    use_instructions=True,
    training_datasets={"CEDRClassification"},
    adapted_from="sergeyzh/BERTA",
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)
