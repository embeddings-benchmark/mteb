from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, default_collate

from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.model_implementations.argus_qwen35 import ArgusColQwen35Wrapper
from mteb.models.model_implementations.colqwen_models import ColQwen3_5Wrapper
from mteb.models.model_implementations.evie_models import EvieWrapper
from mteb.models.model_implementations.ops_colqwen3_models import OpsColQwen3Wrapper

IMAGE_TOKEN = [1.0, 0.0, 0.0]
TEXT_TOKEN_A = [0.0, 1.0, 0.0]
TEXT_TOKEN_B = [0.0, 0.0, 1.0]
PADDING = [0.0, 0.0, 0.0]


class DummyProcessor:
    @staticmethod
    def _process(token_ids) -> dict[str, torch.Tensor]:
        max_len = max(len(ids) for ids in token_ids)
        input_ids = torch.tensor(
            [[0] * (max_len - len(ids)) + list(ids) for ids in token_ids]
        )
        return {"input_ids": input_ids, "attention_mask": input_ids.ne(0).long()}

    def process_images(self, images):
        return self._process([[1] * image.width for image in images])

    def process_queries(self, texts):
        return self._process(
            [[{"a": 2, "b": 3}[token] for token in text] for text in texts]
        )

    @staticmethod
    def score_multi_vector(qs, ps, *, device) -> torch.Tensor:
        queries = pad_sequence(tuple(qs), batch_first=True).to(device)
        passages = pad_sequence(tuple(ps), batch_first=True).to(device)
        return torch.einsum("bnd,csd->bcns", queries, passages).amax(dim=-1).sum(dim=-1)


class DummyModel:
    def __call__(self, input_ids, attention_mask) -> torch.Tensor:
        embeddings = torch.nn.functional.one_hot(input_ids, num_classes=4)[..., 1:]
        return (embeddings * attention_mask.unsqueeze(-1)).to(torch.bfloat16)


class DummyArgusModel:
    def __call__(self, input_ids, attention_mask) -> SimpleNamespace:
        return SimpleNamespace(embeddings=DummyModel()(input_ids, attention_mask))


@pytest.fixture(
    params=[ColQwen3_5Wrapper, EvieWrapper, OpsColQwen3Wrapper, ArgusColQwen35Wrapper],
    ids=lambda wrapper_class: wrapper_class.__name__,
)
def wrapper(request):
    wrapper_class = request.param
    encoder = wrapper_class.__new__(wrapper_class)
    encoder.device = "cpu"
    encoder.processor = DummyProcessor()
    if wrapper_class is ArgusColQwen35Wrapper:
        encoder.mdl = DummyArgusModel()
    elif wrapper_class is OpsColQwen3Wrapper:
        encoder.mdl = DummyModel()
    else:
        encoder.model = DummyModel()
    return encoder


def _collate(samples):
    batch = default_collate(samples)
    if "image" in batch:
        batch["image"] = [
            Image.new("RGB", (width, 1)) for width in batch["image"].tolist()
        ]
    return batch


def _encode(wrapper, **columns: list[int] | list[str]):
    inputs = DataLoader(Dataset.from_dict(columns), batch_size=2, collate_fn=_collate)
    return wrapper.encode(
        inputs,
        task_metadata=MockRetrievalTask.metadata,
        hf_split="test",
        hf_subset="default",
        show_progress_bar=False,
    )


def test_image_only(wrapper):
    embeddings = _encode(wrapper, image=[1, 2, 1])
    torch.testing.assert_close(
        embeddings,
        torch.tensor(
            [[PADDING, IMAGE_TOKEN], [IMAGE_TOKEN, IMAGE_TOKEN], [IMAGE_TOKEN, PADDING]]
        ),
    )


def test_text_only(wrapper):
    embeddings = _encode(wrapper, text=["a", "ab", "b"])
    torch.testing.assert_close(
        embeddings,
        torch.tensor(
            [
                [PADDING, TEXT_TOKEN_A],
                [TEXT_TOKEN_A, TEXT_TOKEN_B],
                [TEXT_TOKEN_B, PADDING],
            ]
        ),
    )


@pytest.mark.parametrize(
    "image_length", [2, 3], ids=["equal_lengths", "unequal_lengths"]
)
def test_fused_tokens_and_maxsim(wrapper, image_length):
    embeddings = _encode(wrapper, image=[1, image_length, 1], text=["ab", "a", "b"])

    torch.testing.assert_close(
        embeddings,
        torch.tensor(
            [
                [TEXT_TOKEN_A, TEXT_TOKEN_B, IMAGE_TOKEN]
                + [PADDING] * (image_length - 2),
                [TEXT_TOKEN_A] + [IMAGE_TOKEN] * image_length,
                [TEXT_TOKEN_B, IMAGE_TOKEN] + [PADDING] * (image_length - 1),
            ]
        ),
    )
    query = _encode(wrapper, text=["ab"])
    torch.testing.assert_close(
        wrapper.similarity(query, embeddings), torch.tensor([[2.0, 1.0, 1.0]])
    )


def test_fused_embeddings_respond_to_text(wrapper):
    embeddings = _encode(wrapper, image=[1, 1], text=["a", "b"])
    assert not torch.equal(embeddings[0], embeddings[1])

    query = _encode(wrapper, text=["b"])
    torch.testing.assert_close(
        wrapper.similarity(query, embeddings), torch.tensor([[0.0, 1.0]])
    )
