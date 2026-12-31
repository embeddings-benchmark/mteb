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


def test_multi_column_images_and_captions_stay_row_aligned() -> None:
    """Images and captions of several columns are collected in one pass over the rows.

    Iterating the dataset decodes every column of each row, so images and captions are read
    together rather than in a pass each. Both have to keep the same row-major order, so that
    the scores of a sample pair its own images with its own captions.
    """
    from typing import Any

    import numpy as np
    from datasets import Dataset
    from PIL import Image

    from mteb._evaluators.image.imagetext_pairclassification_evaluator import (
        ImageTextPairClassificationEvaluator,
    )
    from mteb.mocks.mock_tasks import MockImageTextPairClassificationTask
    from mteb.models.abs_encoder import AbsEncoder
    from mteb.timing import TimingStack

    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    images = [Image.new("RGB", (4, 4), color) for color in colors]
    dataset = Dataset.from_dict(
        {
            "image_0": [images[0], images[2]],
            "image_1": [images[1], images[3]],
            "caption_0": ["c00", "c10"],
            "caption_1": ["c01", "c11"],
        }
    )

    encoded_texts: list[str] = []
    encoded_colors: list[tuple[int, ...]] = []

    class RecordingEncoder(AbsEncoder):
        def encode(self, inputs, **kwargs: Any):
            batches = list(inputs)
            for batch in batches:
                encoded_texts.extend(batch.get("text", []))
                encoded_colors.extend(
                    img.getpixel((0, 0)) for img in batch.get("image", [])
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
    assert encoded_colors == colors
