from mteb.models import ModelMeta, SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

presonance_vietnamese_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True, "device": "cpu"},
    name="saa938/presonance-vietnamese-emotion-v1",
    revision="e778d320a76beb4c1fc23ae092db4c189697543d",
    release_date="2026-12-16",
    languages=["vie-Latn"],
    n_parameters=570_738,
    n_embedding_parameters=0,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-nc-sa-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/GreenNode/emotion-vn",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-vietnamese-emotion-v1",
    similarity_fn_name="dot",
    use_instructions=False,
    training_datasets={"EmotionVNClassification"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)
