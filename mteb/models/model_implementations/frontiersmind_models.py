from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

EMBEDDING_NANDI_LANGUAGES = [
    "eng-Latn",
    "asm-Beng",
    "ben-Beng",
    "guj-Gujr",
    "hin-Deva",
    "kan-Knda",
    "mal-Mlym",
    "mar-Deva",
    "npi-Deva",
    "ory-Orya",
    "pan-Guru",
    "tam-Taml",
    "tel-Telu",
    "urd-Arab",
    "hin-Latn",  # romanized text, e.g. Hinglish
    "ara-Arab",
    "ind-Latn",
    "msa-Latn",
]

embedding_nandi_150m = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    # the prompts are read from the model's config_sentence_transformers.json
    loader_kwargs=dict(trust_remote_code=True),
    name="FrontiersMind/EmbeddingNandi-150M",
    model_type=["dense"],
    revision="7bbb72aff9193062c55556adeee631f0c3057c93",
    release_date="2026-11-19",
    languages=EMBEDDING_NANDI_LANGUAGES,
    open_weights=True,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    n_parameters=146_081_536,
    n_embedding_parameters=19_415_040,
    memory_usage_mb=279,
    max_tokens=16384,
    embed_dim=[128, 256, 512, 768],
    license="apache-2.0",
    reference="https://huggingface.co/FrontiersMind/EmbeddingNandi-150M",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="FrontiersMind/NandiBERT-150M",
    # versions the model card was tested with
    extra_requirements_groups=["sentence-transformers>=6.1.0", "transformers>=5.20.2"],
)

embedding_nandi_450m = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    # the prompts are read from the model's config_sentence_transformers.json
    loader_kwargs=dict(trust_remote_code=True),
    name="FrontiersMind/EmbeddingNandi-450M",
    model_type=["dense"],
    revision="e10b3f7c92a2e0257121487e65b7781751f4edb9",
    release_date="2026-11-19",
    languages=EMBEDDING_NANDI_LANGUAGES,
    open_weights=True,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    n_parameters=444_661_760,
    n_embedding_parameters=51_904_512,
    memory_usage_mb=848,
    max_tokens=32768,
    embed_dim=[128, 256, 512, 768, 1024],
    license="apache-2.0",
    reference="https://huggingface.co/FrontiersMind/EmbeddingNandi-450M",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="FrontiersMind/NandiBERT-450M",
    extra_requirements_groups=["sentence-transformers>=6.1.0", "transformers>=5.20.2"],
)
