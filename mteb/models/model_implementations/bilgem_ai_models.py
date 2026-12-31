from __future__ import annotations

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

BILGE_CITATION = """@techreport{tubitakbilgembilgeteam_bilge_2026,
  title       = {Bilge: A Family of Turkish-First Large Language Models},
  author      = {{TÜBİTAK BİLGEM Bilge Team}},
  institution = {TÜBİTAK BİLGEM},
  year        = {2026},
  doi         = {10.5281/zenodo.25545823},
  url         = {https://doi.org/10.5281/zenodo.25545823}
}"""

# Task prompts matching config_sentence_transformers.json on BILGEM-AI/Bilge-embedding-1B.
# Documents take no instruction (the HF config stores a single space stripped before tokenizing).
_QUERY_PROMPT = (
    "Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: "
)
_CLASSIFICATION_PROMPT = "Yönerge: Verilen metni sınıflandırın\nSorgu: "
_CLUSTERING_PROMPT = (
    "Yönerge: Verilen metnin konusunu veya temasını belirleyin\nSorgu: "
)
_STS_PROMPT = "Yönerge: Anlamsal olarak benzer metni getirin\nSorgu: "

BILGE_EMBEDDING_PROMPTS: dict[str, str] = {
    "query": _QUERY_PROMPT,
    "document": "",
    "Retrieval-query": _QUERY_PROMPT,
    "Retrieval-document": "",
    "Reranking-query": _QUERY_PROMPT,
    "Reranking-document": "",
    "Classification": _CLASSIFICATION_PROMPT,
    "MultilabelClassification": _CLASSIFICATION_PROMPT,
    "Clustering": _CLUSTERING_PROMPT,
    "STS": _STS_PROMPT,
    "PairClassification": _STS_PROMPT,
    "BitextMining": _STS_PROMPT,
}

bilge_embedding_1b = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={
        "trust_remote_code": True,
        "model_kwargs": {"dtype": "bfloat16"},
        "model_prompts": BILGE_EMBEDDING_PROMPTS,
    },
    name="BILGEM-AI/Bilge-embedding-1B",
    model_type=["dense"],
    languages=["tur-Latn", "eng-Latn"],
    open_weights=True,
    revision="6bbb99d95649c27e6787f6fb1e54c2d059a3c41c",
    release_date="2026-12-11",
    n_parameters=1_268_058_112,
    n_embedding_parameters=294_912_000,
    memory_usage_mb=2419,
    embed_dim=2048,
    license="https://huggingface.co/BILGEM-AI/Bilge-embedding-1B/blob/main/LICENSE",
    max_tokens=8192,
    reference="https://huggingface.co/BILGEM-AI/Bilge-embedding-1B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    citation=BILGE_CITATION,
    extra_requirements_groups=[
        "sentence-transformers>=5.0.0",
        "transformers>=4.57.1",
    ],
)
