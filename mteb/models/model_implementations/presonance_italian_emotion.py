from mteb.models import ModelMeta, SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

presonance_italian_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True, "device": "cpu"},
    name="saa938/presonance-italian-emotion-v1",
    revision="c3467a0dd64b110432bf1161226fe9915caf0da1",
    release_date="2026-12-16",
    languages=["ita-Latn"],
    n_parameters=1_344_892,
    n_embedding_parameters=0,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=10,
    license="cc-by-sa-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/MattiaSangermano/emit",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-italian-emotion-v1",
    similarity_fn_name="dot",
    use_instructions=False,
    training_datasets={"EmitClassification"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)
