from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

vyakyarth = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="krutrim-ai-labs/Vyakyarth",
    model_type=["dense"],
    # the languages named in the model's README
    languages=[
        "hin-Deva",
        "tam-Taml",
        "ben-Beng",
        "tel-Telu",
        "mar-Deva",
        "kan-Knda",
        "mal-Mlym",
        "guj-Gujr",
        "san-Deva",
        "eng-Latn",
    ],
    open_weights=True,
    revision="34147fdaea33e3a2b85f87af2b97f11ec5b6a88b",
    release_date="2025-02-02",
    n_parameters=278_043_648,
    n_embedding_parameters=192_001_536,
    memory_usage_mb=1061,
    embed_dim=768,
    license="https://huggingface.co/krutrim-ai-labs/Vyakyarth/blob/34147fdaea33e3a2b85f87af2b97f11ec5b6a88b/LICENSE.md",
    max_tokens=512,
    reference="https://huggingface.co/krutrim-ai-labs/Vyakyarth",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    # fine-tuned with contrastive learning on data that is not disclosed
    training_datasets=None,
    adapted_from="sentence-transformers/stsb-xlm-r-multilingual",
    # no paper: the README cites only the GitHub repository
    citation=None,
)
