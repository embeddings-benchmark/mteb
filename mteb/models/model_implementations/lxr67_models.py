"""Public retrieval checkpoint fine-tuned from Qwen3-Embedding-0.6B."""

from mteb.models.model_implementations.qwen3_models import q3e_instruct_loader
from mteb.models.model_meta import ModelMeta

Qwen3_Embedding_0B6_KD = ModelMeta(
    name="lxr67/Qwen3-Embedding-0.6B-KD",
    revision="d34325c5f26c765dbb03981db606b0e3b943e5aa",
    loader=q3e_instruct_loader,
    adapted_from="Qwen/Qwen3-Embedding-0.6B",
    languages=["eng-Latn"],
    model_type=["dense"],
    release_date="2026-11-25",
    open_weights=True,
    n_parameters=595776512,
    n_embedding_parameters=155309056,
    memory_usage_mb=2273,
    embed_dim=1024,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/lxr67/Qwen3-Embedding-0.6B-KD",
    similarity_fn_name="cosine",
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets={
        "MSMARCO",
        "HotpotQA",
        "FEVER",
        "FiQA2018",
        "NFCorpus",
        "SciFact",
    },
)
