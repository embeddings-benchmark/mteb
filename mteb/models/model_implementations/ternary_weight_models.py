from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

if TYPE_CHECKING:
    import torch


def _unpack_ternary(packed: torch.Tensor) -> torch.Tensor:
    """Unpack BitBLAS int2 weights to -1, 0 and 1.

    Each pair of bytes holds eight values of a row, alternating between the two bytes from the lowest bits up:
    https://github.com/microsoft/BitBLAS/blob/v0.1.0/bitblas/quantization/utils.py#L73
    """
    import torch

    byte_pairs = packed.view(torch.uint8).unflatten(1, (-1, 1, 2))
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.uint8).unsqueeze(1)
    return ((byte_pairs >> shifts) & 3).flatten(1).float() - 2


class TernaryWeightWrapper(SentenceTransformerEncoderWrapper):
    """Loads the packed ternary weights of the linear layers into a standard BERT.

    The model's own code runs them with BitBLAS, which needs a CUDA GPU. transformers does not know the packed format
    and warns that the linear layers are newly initialized; they are filled in afterwards.
    """

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        super().__init__(model, revision=revision, device=device, **kwargs)
        state = load_file(
            hf_hub_download(model, "model.safetensors", revision=revision)
        )
        with torch.no_grad():
            for name, layer in self.model[0].auto_model.named_modules():
                if isinstance(layer, torch.nn.Linear):
                    prefix = f"bert.{name}"
                    layer.weight.copy_(
                        _unpack_ternary(state[f"{prefix}.qweight"])
                        * state[f"{prefix}.alpha"]
                    )
                    layer.bias.copy_(state[f"{prefix}.b"])


malenia1__ternary_weight_embedding = ModelMeta(
    name="malenia1/ternary-weight-embedding",
    model_type=["dense"],
    revision="a1208fb7f646647bb62639fd2e1eb6cc2ef3738e",
    release_date="2024-10-23",
    languages=None,
    loader=TernaryWeightWrapper,
    n_parameters=98688000,
    n_embedding_parameters=None,
    memory_usage_mb=158,
    max_tokens=512.0,
    embed_dim=1792,
    license=None,
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/malenia1/ternary-weight-embedding",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=None,
    training_datasets=None,
    adapted_from="ternary-weight-embedding",
    superseded_by=None,
)
