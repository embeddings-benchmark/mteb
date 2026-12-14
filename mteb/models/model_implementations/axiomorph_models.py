"""Axiomorph Research compact (<100M) English dense text embedding models."""

from __future__ import annotations

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

from .arctic_models import arctic_v1_training_datasets
from .bge_models import bge_training_data

AXIOMORPH_QUERY_PROMPTS = {
    "query": "Represent this sentence for searching relevant passages: ",
}

AXIOMORPH_EMBEDDINGS_CITATION = """@misc{axiomorph_embeddings_sub100m_2026,
  author = {Melcher, Dan and {Axiomorph Research}},
  publisher = {Hugging Face},
  title = {{Axiomorph Sub-100M English Dense Text Embedding Checkpoints}},
  url = {https://github.com/axiomorph-research/benchmarks/tree/main/embeddings},
  year = {2026},
}
"""

axiomorph_bge_base_99m_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"model_prompts": AXIOMORPH_QUERY_PROMPTS},
    name="axiomorph-research/Axiomorph-BGE-Base-99M-v1",
    model_type=["dense"],
    revision="5673503ea1741452bae3de472b937646e7d1df1c",
    release_date="2026-12-14",
    languages=["eng-Latn"],
    n_parameters=99_153_600,
    n_embedding_parameters=23_440_896,
    memory_usage_mb=378,
    max_tokens=512,
    embed_dim=768,
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    reference="https://huggingface.co/axiomorph-research/Axiomorph-BGE-Base-99M-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=bge_training_data,
    adapted_from="BAAI/bge-base-en-v1.5",
    superseded_by=None,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    citation=AXIOMORPH_EMBEDDINGS_CITATION,
    contacts=["dmelcher5151"],
)

axiomorph_arctic_embed_99m_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"model_prompts": AXIOMORPH_QUERY_PROMPTS},
    name="axiomorph-research/Axiomorph-Arctic-Embed-99M-v1",
    model_type=["dense"],
    revision="3d61293724b1691f12f060458a55c18f048b5b8e",
    release_date="2026-12-14",
    languages=["eng-Latn"],
    n_parameters=99_153_600,
    n_embedding_parameters=23_440_896,
    memory_usage_mb=378,
    max_tokens=512,
    embed_dim=768,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    reference="https://huggingface.co/axiomorph-research/Axiomorph-Arctic-Embed-99M-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=arctic_v1_training_datasets,
    adapted_from="Snowflake/snowflake-arctic-embed-m-v1.5",
    superseded_by=None,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    citation=AXIOMORPH_EMBEDDINGS_CITATION,
    contacts=["dmelcher5151"],
)
