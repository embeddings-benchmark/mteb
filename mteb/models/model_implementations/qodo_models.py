from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

qodo_languages = [
    "python-Code",
    "c++-Code",
    "c#-Code",
    "go-Code",
    "java-Code",
    "javascript-Code",
    "php-Code",
    "ruby-Code",
    "typescript-Code",
]


qodo_languages = [
    "python-Code",
    "c++-Code",
    "c#-Code",
    "go-Code",
    "java-Code",
    "javascript-Code",
    "php-Code",
    "ruby-Code",
    "typescript-Code",
]


Qodo_Embed_1_1_5B = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    # bidirectional through `is_causal` in config.json, which transformers honours since 5.2.0
    extra_requirements_groups=["transformers>=5.2.0"],
    name="Qodo/Qodo-Embed-1-1.5B",
    model_type=["dense"],
    languages=qodo_languages,
    open_weights=True,
    revision="84bbef079b32e8823ec226d4e9e92902706b0eb6",
    release_date="2025-02-19",
    n_parameters=1543268864,
    n_embedding_parameters=232_928_256,
    memory_usage_mb=6776,
    embed_dim=1536,
    license="https://huggingface.co/Qodo/Qodo-Embed-1-1.5B/blob/00edfbba8ea9f7810af5ba914c52bc26c6c4f9fc/LICENSE",
    max_tokens=32768,
    reference="https://huggingface.co/Qodo/Qodo-Embed-1-1.5B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="Alibaba-NLP/gte-Qwen2-1.5B-instruct",
)

Qodo_Embed_1_7B = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    # bidirectional through `is_causal` in config.json, which transformers honours since 5.2.0
    extra_requirements_groups=["transformers>=5.2.0"],
    name="Qodo/Qodo-Embed-1-7B",
    model_type=["dense"],
    languages=qodo_languages,
    open_weights=True,
    revision="f9edd9bf7f687c0e832424058e265120f603cd81",
    release_date="2025-02-24",
    n_parameters=7069121024,
    n_embedding_parameters=543499264,
    memory_usage_mb=29040,
    embed_dim=3584,
    license="https://huggingface.co/Qodo/Qodo-Embed-1-7B/blob/f9edd9bf7f687c0e832424058e265120f603cd81/LICENSE",
    max_tokens=32768,
    reference="https://huggingface.co/Qodo/Qodo-Embed-1-7B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="Alibaba-NLP/gte-Qwen2-7B-instruct",
)
