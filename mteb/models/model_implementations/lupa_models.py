from __future__ import annotations

from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import CrossEncoderWrapper

from .ettin_models import _ETTIN_V1_TRAINING_DATA

lupa_68m = ModelMeta(
    loader=CrossEncoderWrapper,
    loader_kwargs=dict(max_length=1024),
    name="bartlomein/lupa-68m",
    model_type=["cross-encoder"],
    revision="ddc535064f14c8ab15755c55571684ba89c33f17",
    release_date="2026-12-26",
    languages=[
        "eng-Latn",
        "c-Code",
        "c++-Code",
        "go-Code",
        "java-Code",
        "javascript-Code",
        "php-Code",
        "python-Code",
        "ruby-Code",
        "rust-Code",
        "typescript-Code",
    ],
    n_parameters=68_144_640,
    n_embedding_parameters=25_788_416,
    memory_usage_mb=260,
    max_tokens=1024,
    embed_dim=None,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    # Fine-tuned on public GitHub data, SWE-rebench, SWE-smith and BeetleBox,
    # none of which are in MTEB. This is the training data of the base model.
    training_datasets=_ETTIN_V1_TRAINING_DATA,
    adapted_from="cross-encoder/ettin-reranker-68m-v1",
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/bartlomein/lupa-68m",
    citation=r"""@misc{tyrpien_lupa_2026,
  title  = {Lupa 68M: a small code reranker for coding agents},
  author = {Bartlomiej Tyrpien},
  year   = {2026},
  url    = {https://huggingface.co/bartlomein/lupa-68m}
}""",
    contacts=["bartlomein"],
)
