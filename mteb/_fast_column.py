"""Fast extraction of a single Hugging Face `datasets.Dataset` column."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from datasets import Dataset


def fast_column_to_list(dataset: Dataset, column_name: str) -> list[Any]:
    """Extract a column as a plain list; much faster than `dataset[column_name]`, which is slow to index item-by-item.

    Don't use this for image/audio/video (multimodal) columns.
    """
    return cast("list[Any]", dataset.select_columns([column_name])[:][column_name])
