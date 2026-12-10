import pytest

torch = pytest.importorskip("torch")

from mteb.models.model_implementations.mistral_multimodal_models import (  # noqa: E402
    late_fusion_encode,
)


def _encode(items, convert_to_tensor=True, **kwargs: object):
    """Stub of a model that refuses mixed inputs and embeds image / text as fixed unit vectors."""
    assert all(len(item) == 1 for item in items), "mixed input reached the model"
    vectors = {"image": [1.0, 0.0], "text": [0.0, 1.0]}
    return torch.tensor([vectors[next(iter(item))] for item in items])


def test_single_modality_is_passed_through():
    out = late_fusion_encode(_encode, [{"text": "a"}, {"text": "b"}])
    assert torch.equal(out, torch.tensor([[0.0, 1.0], [0.0, 1.0]]))


def test_mixed_modalities_are_averaged_and_normalized():
    out = late_fusion_encode(_encode, [{"image": object(), "text": "a"}] * 2)
    expected = torch.tensor([[1.0, 1.0]]).repeat(2, 1) / 2**0.5
    assert torch.allclose(out, expected)
