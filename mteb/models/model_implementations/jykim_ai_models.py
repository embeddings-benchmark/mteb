from __future__ import annotations

from typing import Any

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper


class RBLTMEmbedWrapper(SentenceTransformerEncoderWrapper):
    """Apply the bidirectional attention and FP32 pooling used by RB-LTM-EMBED-V1.

    Ministral 3 initializes a causal flag per attention layer even when the
    config is bidirectional. The final hidden states must also reach the mean
    pooling and normalization modules in FP32, including on unpadded batches.
    https://huggingface.co/JYKIM-AI/RB-LTM-EMBED-V1#sentence-transformers
    """

    def __init__(self, model: str, revision: str | None = None, **kwargs: Any) -> None:
        super().__init__(model, revision=revision, **kwargs)
        backbone = self.model[0].auto_model
        for layer in backbone.layers:
            layer.self_attn.is_causal = False
        backbone.norm.register_forward_hook(
            lambda _module, _inputs, output: output.float()
        )


rb_ltm_embed_v1 = ModelMeta(
    loader=RBLTMEmbedWrapper,
    loader_kwargs={"model_kwargs": {"dtype": "bfloat16"}},
    name="JYKIM-AI/RB-LTM-EMBED-V1",
    revision="8a1f4a8c5be4ac26934d0734bc405849fd698b80",
    release_date="2026-12-24",
    languages=["eng-Latn"],
    n_parameters=7_952_683_008,
    n_embedding_parameters=536_870_912,
    memory_usage_mb=15169,
    max_tokens=4096,
    embed_dim=4096,
    license="openmdw-1.1",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/JYKIM-AI/RB-LTM-EMBED-V1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets={"FriendsQA", "Molweni", "PersonaMem-v2", "SQuAD"},
    adapted_from="nvidia/Nemotron-3-Embed-8B-BF16",
    contacts=["JaeyoungReboott"],
    extra_requirements_groups=[
        "sentence-transformers>=6.3.0",
        "transformers[torch]>=5.27.1",
    ],
)
