from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from mteb._create_dataloaders import (
    _create_dataloader_from_texts,
    _transform_image_to_rgb,
)
from mteb._evaluators.evaluator import Evaluator
from mteb._fast_column import fast_column_to_list
from mteb.similarity_functions import _convert_to_tensor

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    import torch
    from datasets import Dataset
    from PIL.Image import Image

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models.models_protocols import EncoderProtocol
    from mteb.timing import TimingStack
    from mteb.types import Array, EncodeKwargs
    from mteb.types._encoder_io import ImageInput


logger = logging.getLogger(__name__)


def _build_image_dataset(
    images: list[Image],
) -> torch.utils.data.Dataset[dict[str, Any]]:
    """Wrap `images` in a torch map-style dataset.

    The class is defined here rather than at module scope because subclassing
    `torch.utils.data.Dataset` executes at import time, which would make importing this module
    require torch.
    """
    import torch

    class CustomImageDataset(torch.utils.data.Dataset[dict[str, Any]]):
        def __init__(
            self,
            images: list[Image],
        ):
            self.images = images

        def __len__(self) -> int:
            return len(self.images)

        def __getitem__(self, index: int) -> dict[str, Image]:
            return {
                "image": self.images[index],
            }

        def select(self, indices: Iterable[int]) -> CustomImageDataset:
            return CustomImageDataset([self.images[index] for index in indices])

        def __reduce__(self) -> tuple[Any, ...]:
            # rebuilt through `_build_image_dataset`, as a local class cannot be pickled into
            # DataLoader worker processes (`num_proc > 1`)
            return _build_image_dataset, (self.images,)

        @property
        def features(self) -> dict[str, Any]:
            # for correct wrapper handling
            return {"image": []}

    return CustomImageDataset(images)


def _image_collate_fn(batch: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Collate function for image batches; module level so worker processes can unpickle it."""
    return {"image": [item["image"] for item in batch]}


class ImageTextPairClassificationEvaluator(Evaluator):
    """Evaluate a model based on the similarity of the embeddings by calculating the accuracy of identifying similar and dissimilar image caption pairs.

    The goal is to find the correct image for each caption and the correct caption for each image.
    This is done by computing the similarities between each image and each caption.
    The results are written in a CSV. If a CSV already exists, then values are appended.
    The labels need to be 0 for dissimilar pairs and 1 for similar pairs.

    Args:
        images: Each row is a list of images.
        texts: Each row is a list of captions.
        batch_size: Batch size used to compute embeddings
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        images_column_names: str | Sequence[str],
        texts_column_names: str | Sequence[str],
        num_images_per_sample: int,
        num_texts_per_sample: int,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        timer: TimingStack,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        self.dataset = dataset
        self.images_column_names = images_column_names
        self.texts_column_names = texts_column_names
        self.num_images_per_sample = num_images_per_sample
        self.num_texts_per_sample = num_texts_per_sample
        self.task_metadata = task_metadata
        self.hf_split = hf_split
        self.hf_subset = hf_subset
        self.timer = timer

    def __call__(
        self,
        model: EncoderProtocol,
        *,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
    ) -> list[torch.Tensor]:
        import torch.nn.functional as F
        from torch.utils.data import DataLoader

        def normalize(embeddings: Array, count: int) -> torch.Tensor:
            tensor = _convert_to_tensor(embeddings)
            return F.normalize(tensor, dim=-1).view(len(self.dataset), count, -1)

        if isinstance(self.images_column_names, str):
            images = self.dataset[self.images_column_names]
        else:
            images = [
                row[col]
                for row in self.dataset.select_columns(list(self.images_column_names))
                for col in self.images_column_names
            ]

        images = [_transform_image_to_rgb(img) for img in images]

        if isinstance(self.texts_column_names, str):
            texts = fast_column_to_list(self.dataset, self.texts_column_names)
        else:
            text_columns = [
                fast_column_to_list(self.dataset, col)
                for col in self.texts_column_names
            ]
            texts = [text for row in zip(*text_columns, strict=True) for text in row]

        with self.timer("Encoding texts", split=self.hf_split, subset=self.hf_subset):
            text_embeddings = model.encode(
                _create_dataloader_from_texts(
                    texts,
                    num_proc=num_proc,
                    **encode_kwargs,
                ),
                task_metadata=self.task_metadata,
                hf_subset=self.hf_subset,
                hf_split=self.hf_split,
                **encode_kwargs,
            )

        norm_text_embeddings = normalize(text_embeddings, self.num_texts_per_sample)

        _image_dl = cast(
            "DataLoader[ImageInput]",
            DataLoader(
                _build_image_dataset(images),
                batch_size=encode_kwargs.get("batch_size", 32),
                collate_fn=_image_collate_fn,
                num_workers=num_proc if num_proc is not None and num_proc > 1 else 0,
            ),
        )

        with self.timer("Encoding images", split=self.hf_split, subset=self.hf_subset):
            image_embeddings = model.encode(
                _image_dl,
                task_metadata=self.task_metadata,
                hf_subset=self.hf_subset,
                hf_split=self.hf_split,
                **encode_kwargs,
            )
        norm_image_embeddings = normalize(image_embeddings, self.num_images_per_sample)

        all_scores = []

        with self.timer("Scoring", split=self.hf_split, subset=self.hf_subset):
            for img_emb, txt_emb in zip(
                norm_image_embeddings, norm_text_embeddings, strict=True
            ):
                scores = (
                    img_emb @ txt_emb.t()
                )  # shape = (num_images_per_sample x num_texts_per_sample)
                all_scores.append(scores)
        return all_scores
