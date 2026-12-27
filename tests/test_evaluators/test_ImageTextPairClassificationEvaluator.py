"""Tests for `mteb._evaluators.image.imagetext_pairclassification_evaluator`."""

from __future__ import annotations


def test_image_dataset_works_in_dataloader_worker_processes() -> None:
    """With `num_proc > 1` the image dataset and collate fn are pickled into worker processes.

    `spawn` (the default on macOS and Windows) cannot pickle anything defined inside a function.
    """
    from PIL import Image
    from torch.utils.data import DataLoader

    from mteb._evaluators.image.imagetext_pairclassification_evaluator import (
        _build_image_dataset,
        _image_collate_fn,
    )

    loader = DataLoader(
        _build_image_dataset([Image.new("RGB", (8, 8)) for _ in range(3)]),
        batch_size=2,
        num_workers=2,
        collate_fn=_image_collate_fn,
        multiprocessing_context="spawn",
    )
    assert [len(batch["image"]) for batch in loader] == [2, 1]


def test_multi_column_captions_do_not_redecode_images(monkeypatch) -> None:
    """Reading multiple caption columns must not decode the image columns a second time."""
    from typing import Any

    import numpy as np
    from datasets import Dataset
    from datasets import Image as ImageFeature
    from PIL import Image

    from mteb._evaluators.image.imagetext_pairclassification_evaluator import (
        ImageTextPairClassificationEvaluator,
    )
    from mteb.mocks.mock_tasks import MockImageTextPairClassificationTask
    from mteb.models.abs_encoder import AbsEncoder
    from mteb.timing import TimingStack

    red, blue = Image.new("RGB", (4, 4), "red"), Image.new("RGB", (4, 4), "blue")
    dataset = Dataset.from_dict(
        {
            "image_0": [red, blue],
            "image_1": [blue, red],
            "caption_0": ["c00", "c10"],
            "caption_1": ["c01", "c11"],
        }
    )

    decode_calls = 0
    original_decode = ImageFeature.decode_example

    def counting_decode(self, value, token_per_repo_id=None):
        nonlocal decode_calls
        decode_calls += 1
        return original_decode(self, value, token_per_repo_id=token_per_repo_id)

    monkeypatch.setattr(ImageFeature, "decode_example", counting_decode)

    encoded_texts: list[str] = []

    class RecordingEncoder(AbsEncoder):
        def encode(self, inputs, **kwargs: Any):
            batches = list(inputs)
            if "text" in batches[0]:
                encoded_texts.extend(
                    text for batch in batches for text in batch["text"]
                )
            n = sum(len(next(iter(batch.values()))) for batch in batches)
            return np.ones((n, 2), dtype=np.float32)

    evaluator = ImageTextPairClassificationEvaluator(
        dataset,
        images_column_names=["image_0", "image_1"],
        texts_column_names=["caption_0", "caption_1"],
        num_images_per_sample=2,
        num_texts_per_sample=2,
        task_metadata=MockImageTextPairClassificationTask.metadata,
        hf_split="test",
        hf_subset="default",
        timer=TimingStack(),
    )
    scores = evaluator(RecordingEncoder(), encode_kwargs={"batch_size": 2})

    assert len(scores) == 2
    assert encoded_texts == ["c00", "c01", "c10", "c11"]
    assert decode_calls == 4
