from mteb.models import ModelMeta, SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

presonance_persian_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True, "device": "cpu"},
    name="saa938/presonance-persian-emotion-v1",
    revision="261f82bd17d07b7f49f0af07b3693f5c0e6e35c2",
    release_date="2026-12-16",
    languages=["fas-Arab"],
    n_parameters=1_598_330,
    n_embedding_parameters=0,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=6,
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/persian_text_emotion",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-persian-emotion-v1",
    similarity_fn_name="dot",
    use_instructions=False,
    training_datasets={"PersianTextEmotion", "PersianTextEmotion.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)
