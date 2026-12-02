from mteb.models import ModelMeta, SentenceTransformerEncoderWrapper

sanad_qmine = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="MajdiA/SANAD-Qmine",
    revision="eb9c705837149b65dc4793b8a80e356333996520",
    release_date="2026-12-02",
    languages=["eng-Latn"],
    n_embedding_parameters=31_254_528,
    memory_usage_mb=1242,
    max_tokens=512,
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/scifact",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/MajdiA/SANAD-Qmine",
    similarity_fn_name="cosine",
    use_instructions=True,
    training_datasets={
        "MLQARetrieval",
        "SciFact",
        "NQHardNegatives",
        "NQ",
        "AmazonReviewsClassification",
        "DuRetrieval",
        "NQ-NL",
    },
    adapted_from="BAAI/bge-large-en-v1.5",
    superseded_by=None,
    citation=None,
    # Majdi Shokri (majdiatsshokri@gmail.com)
    contacts=["majdishokri"],
    loader_kwargs={
        "model_prompts": {
            "query": "Represent this sentence for searching relevant passages: ",
            "document": "",
        },
        "model_kwargs": {"torch_dtype": "float32"},
    },
    embed_dim=1024,
    n_parameters=335141888,
)
