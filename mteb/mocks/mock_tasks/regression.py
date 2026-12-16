from __future__ import annotations

from typing import Any, ClassVar

from datasets import Dataset, DatasetDict

from mteb.abstasks.regression import AbsTaskRegression
from mteb.abstasks.task_metadata import TaskMetadata

from .create_mock_samples import (
    create_mock_images,
)

general_args = {
    "description": "A lightweight mock regression task designed for testing, debugging, and local model verification within the MTEB framework.",
    "reference": "https://github.com/embeddings-benchmark/mteb",
    "dataset": {
        "path": "NA",
        "revision": "NA",
    },
    "category": "t2t",
    "eval_splits": ["test"],
    "eval_langs": ["eng-Latn"],
    "date": ("2022-12-22", "2022-12-22"),
    "dialect": ["Written"],
    "domains": [],
    "task_subtypes": [],
    "license": "cc-by-4.0",
    "annotations_creators": "derived",
    "modalities": ["text"],
    "sample_creation": "found",
    "bibtex_citation": "",
}


class MockRegressionTask(AbsTaskRegression):
    expected_stats = {
        "test": {
            "num_samples": 2,
            "samples_in_train": 1,
            "text_statistics": {
                "total_text_length": 52,
                "min_text_length": 23,
                "average_text_length": 26.0,
                "max_text_length": 29,
                "unique_texts": 2,
            },
            "image_statistics": None,
            "audio_statistics": None,
            "video_statistics": None,
            "values_statistics": {"min_score": 0.0, "avg_score": 0.5, "max_score": 1.0},
        },
        "train": {
            "num_samples": 2,
            "samples_in_train": None,
            "text_statistics": {
                "total_text_length": 53,
                "min_text_length": 23,
                "average_text_length": 26.5,
                "max_text_length": 30,
                "unique_texts": 2,
            },
            "image_statistics": None,
            "audio_statistics": None,
            "video_statistics": None,
            "values_statistics": {"min_score": 0.0, "avg_score": 0.5, "max_score": 1.0},
        },
    }

    metadata = TaskMetadata(
        type="Regression",
        name="MockRegressionTask",
        main_score="kendalltau",
        **general_args,
    )

    def load_data(self, **kwargs: Any):
        train_texts = ["This is a test sentence", "This is another train sentence"]
        test_texts = ["This is a test sentence", "This is another test sentence"]
        train_values = [1.0, 0.0]
        test_values = [1.0, 0.0]

        self.dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "text": test_texts,
                        "value": test_values,
                    }
                ),
                "train": Dataset.from_dict(
                    {
                        "text": train_texts,
                        "value": train_values,
                    }
                ),
            }
        )
        self.data_loaded = True


class MockLargeRegressionTask(AbsTaskRegression):
    """Regression mock task with a train split larger than `n_samples`, to exercise real subsampling.

    `MockRegressionTask`'s own train split (2 rows) is always smaller than `n_samples`, so it never
    reaches the undersampling code; this one does. `train_values` repeats 5 distinct values, like
    the publication years of `RuSciBenchYearPublRegression`: undersampling per distinct value caps
    the split at `5 * samples_per_label = 40` rows instead of `n_samples`. `n_samples` cannot go
    below the 10 quantile bins of `AbsTaskRegression.stratified_subsampling`.
    """

    metadata = TaskMetadata(
        type="Regression",
        name="MockLargeRegressionTask",
        main_score="kendalltau",
        **general_args,
    )

    n_experiments: int = 2
    n_samples: int = 10
    train_values: ClassVar[list[float]] = [float(2010 + (i % 5)) for i in range(200)]

    def load_data(self, **kwargs: Any) -> None:
        self.dataset = DatasetDict(
            {
                "train": Dataset.from_dict(
                    {
                        "text": [f"train {i}" for i in range(len(self.train_values))],
                        "value": self.train_values,
                    }
                ),
                "test": Dataset.from_dict(
                    {
                        "text": [f"test {i}" for i in range(10)],
                        "value": [float(i) for i in range(10)],
                    }
                ),
            }
        )
        self.data_loaded = True


class MockLargeContinuousRegressionTask(MockLargeRegressionTask):
    """`MockLargeRegressionTask` with a distinct target value per row.

    Undersampling per distinct value keeps every row here, so every experiment would train on the
    same full split; stratified subsampling bins the values instead.
    """

    metadata = TaskMetadata(
        type="Regression",
        name="MockLargeContinuousRegressionTask",
        main_score="kendalltau",
        **general_args,
    )

    train_values: ClassVar[list[float]] = [i / 200 for i in range(200)]


class MockImageRegressionTask(AbsTaskRegression):
    expected_stats = {
        "test": {
            "num_samples": 2,
            "samples_in_train": 0,
            "text_statistics": None,
            "image_statistics": {
                "min_image_width": 100,
                "average_image_width": 100.0,
                "max_image_width": 100,
                "min_image_height": 100,
                "average_image_height": 100.0,
                "max_image_height": 100,
                "unique_images": 2,
                "black_or_white_images": 0,
            },
            "audio_statistics": None,
            "video_statistics": None,
            "values_statistics": {"min_score": 0.0, "avg_score": 0.5, "max_score": 1.0},
        },
        "train": {
            "num_samples": 2,
            "samples_in_train": None,
            "text_statistics": None,
            "image_statistics": {
                "min_image_width": 100,
                "average_image_width": 100.0,
                "max_image_width": 100,
                "min_image_height": 100,
                "average_image_height": 100.0,
                "max_image_height": 100,
                "unique_images": 2,
                "black_or_white_images": 0,
            },
            "audio_statistics": None,
            "video_statistics": None,
            "values_statistics": {"min_score": 0.0, "avg_score": 0.5, "max_score": 1.0},
        },
    }

    metadata = TaskMetadata(
        type="Regression",
        name="MockImageRegressionTask",
        main_score="kendalltau",
        **general_args,
    )
    metadata.modalities = ["image"]
    metadata.category = "i2c"
    input_column_name = "image"

    def load_data(self, **kwargs: Any):
        train_images = create_mock_images(self.np_rng)
        test_images = create_mock_images(self.np_rng)

        train_values = [1.0, 0.0]
        test_values = [1.0, 0.0]

        self.dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "image": test_images,
                        "value": test_values,
                    }
                ),
                "train": Dataset.from_dict(
                    {
                        "image": train_images,
                        "value": train_values,
                    }
                ),
            }
        )
        self.data_loaded = True
