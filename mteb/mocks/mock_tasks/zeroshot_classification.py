from __future__ import annotations

from typing import Any

import numpy as np
from datasets import Audio, Dataset, DatasetDict

from mteb.abstasks.task_metadata import TaskMetadata
from mteb.abstasks.zeroshot_classification import (
    AbsTaskZeroShotClassification,
)

from .create_mock_samples import (
    create_mock_audio,
    create_mock_images,
    create_mock_video_bytes,
)

general_args = {
    "description": "A lightweight mock zeroshot classification task designed for testing, debugging, and local model verification within the MTEB framework.",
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


class MockZeroShotClassificationTask(AbsTaskZeroShotClassification):
    expected_stats = {
        "test": {
            "num_samples": 4,
            "num_queries": 2,
            "num_documents": 2,
            "number_of_characters": 52,
            "documents_text_statistics": {
                "total_text_length": 52,
                "min_text_length": 23,
                "average_text_length": 26.0,
                "max_text_length": 29,
                "unique_texts": 2,
            },
            "documents_image_statistics": None,
            "documents_audio_statistics": None,
            "documents_video_statistics": None,
            "queries_text_statistics": None,
            "queries_image_statistics": {
                "min_image_width": 100,
                "average_image_width": 100.0,
                "max_image_width": 100,
                "min_image_height": 100,
                "average_image_height": 100.0,
                "max_image_height": 100,
                "unique_images": 2,
                "black_or_white_images": 0,
            },
            "queries_audio_statistics": None,
            "queries_video_statistics": None,
            "relevant_docs_statistics": {
                "num_relevant_docs": 2,
                "min_relevant_docs_per_query": 1,
                "average_relevant_docs_per_query": 1.0,
                "max_relevant_docs_per_query": 1,
                "unique_relevant_docs": 2,
                "num_missing_query_ids": 0,
                "num_missing_corpus_ids": 0,
                "queries_with_all_gold_black_or_white": 0,
            },
            "top_ranked_statistics": None,
        }
    }

    metadata = TaskMetadata(
        type="ZeroShotClassification",
        name="MockZeroShotClassification",
        main_score="accuracy",
        **general_args,
    )
    metadata.modalities = ["image", "text"]
    metadata.category = "i2t"

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        images = create_mock_images(self.np_rng)
        labels = [0, 1]

        self.dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "image": images,
                        "label": labels,
                    }
                ),
            }
        )
        super().load_data()

    def get_candidate_labels(self) -> list[str]:  # noqa: PLR6301
        return ["This is a test sentence", "This is another test sentence"]


class MockTextZeroShotClassificationTask(AbsTaskZeroShotClassification):
    expected_stats = {
        "test": {
            "num_samples": 4,
            "num_queries": 2,
            "num_documents": 2,
            "number_of_characters": 104,
            "documents_text_statistics": {
                "total_text_length": 52,
                "min_text_length": 23,
                "average_text_length": 26.0,
                "max_text_length": 29,
                "unique_texts": 2,
            },
            "documents_image_statistics": None,
            "documents_audio_statistics": None,
            "documents_video_statistics": None,
            "queries_text_statistics": {
                "total_text_length": 52,
                "min_text_length": 23,
                "average_text_length": 26.0,
                "max_text_length": 29,
                "unique_texts": 2,
            },
            "queries_image_statistics": None,
            "queries_audio_statistics": None,
            "queries_video_statistics": None,
            "relevant_docs_statistics": {
                "num_relevant_docs": 2,
                "min_relevant_docs_per_query": 1,
                "average_relevant_docs_per_query": 1.0,
                "max_relevant_docs_per_query": 1,
                "unique_relevant_docs": 2,
                "num_missing_query_ids": 0,
                "num_missing_corpus_ids": 0,
                "queries_with_all_gold_black_or_white": 0,
            },
            "top_ranked_statistics": None,
        }
    }

    metadata = TaskMetadata(
        type="ZeroShotClassification",
        name="MockTextZeroShotClassification",
        main_score="accuracy",
        **general_args,
    )
    metadata.modalities = ["text"]
    metadata.category = "t2t"
    input_column_name = "text"

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        texts = ["This is a test sentence", "This is another test sentence"]
        # String labels matching `get_candidate_labels` cover the string-label
        # code path; they are mapped to candidate indices during evaluation.
        labels = ["This is a test sentence", "This is another test sentence"]

        self.dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "text": texts,
                        "label": labels,
                    }
                ),
            }
        )
        super().load_data()

    def get_candidate_labels(self) -> list[str]:  # noqa: PLR6301
        return ["This is a test sentence", "This is another test sentence"]


class MockAudioZeroshotClassificationTask(AbsTaskZeroShotClassification):
    input_column_name: str = "audio"
    label_column_name: str = "label"

    expected_stats = {
        "test": {
            "num_samples": 4,
            "num_queries": 2,
            "num_documents": 2,
            "number_of_characters": 40,
            "documents_text_statistics": {
                "total_text_length": 40,
                "min_text_length": 20,
                "average_text_length": 20.0,
                "max_text_length": 20,
                "unique_texts": 2,
            },
            "documents_image_statistics": None,
            "documents_audio_statistics": None,
            "documents_video_statistics": None,
            "queries_text_statistics": None,
            "queries_image_statistics": None,
            "queries_audio_statistics": {
                "total_duration_seconds": 2.0,
                "min_duration_seconds": 1.0,
                "average_duration_seconds": 1.0,
                "max_duration_seconds": 1.0,
                "unique_audios": 2,
                "average_sampling_rate": 16000.0,
                "sampling_rates": {16000: 2},
            },
            "queries_video_statistics": None,
            "relevant_docs_statistics": {
                "num_relevant_docs": 2,
                "min_relevant_docs_per_query": 1,
                "average_relevant_docs_per_query": 1.0,
                "max_relevant_docs_per_query": 1,
                "unique_relevant_docs": 2,
                "num_missing_query_ids": 0,
                "num_missing_corpus_ids": 0,
                "queries_with_all_gold_black_or_white": 0,
            },
            "top_ranked_statistics": None,
        }
    }

    metadata = TaskMetadata(
        type="AudioZeroshotClassification",
        name="MockAudioZeroshotClassification",
        main_score="accuracy",
        **general_args,
    )
    metadata.modalities = ["audio", "text"]
    metadata.category = "a2c"

    def load_data(self, **kwargs: Any):
        mock_audio = create_mock_audio(self.np_rng)
        labels = np.array([0, 1])  # Convert labels to numpy array

        self.dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "audio": mock_audio,
                        "label": labels,
                    }
                ),
            }
        )
        self.dataset = self.dataset.cast_column("audio", Audio())
        super().load_data()

    def get_candidate_labels(self) -> list[str]:  # noqa: PLR6301
        """Return the text candidates for zeroshot classification"""
        return ["This is sound type 0", "This is sound type 1"]


class MockVideoZeroshotClassificationTask(AbsTaskZeroShotClassification):
    input_column_name: str = "video"
    label_column_name: str = "label"

    expected_stats = {
        "test": {
            "num_samples": 4,
            "num_queries": 2,
            "num_documents": 2,
            "number_of_characters": 40,
            "documents_text_statistics": {
                "total_text_length": 40,
                "min_text_length": 20,
                "average_text_length": 20.0,
                "max_text_length": 20,
                "unique_texts": 2,
            },
            "documents_image_statistics": None,
            "documents_audio_statistics": None,
            "documents_video_statistics": None,
            "queries_text_statistics": None,
            "queries_image_statistics": None,
            "queries_audio_statistics": None,
            "queries_video_statistics": {
                "total_duration_seconds": 2.0,
                "total_frames": 48,
                "min_width": 64,
                "average_width": 64.0,
                "max_width": 64,
                "min_height": 64,
                "average_height": 64.0,
                "max_height": 64,
                "min_duration_seconds": 1.0,
                "average_duration_seconds": 1.0,
                "max_duration_seconds": 1.0,
                "unique_videos": 2,
                "average_fps": 24.0,
                "fps": {24: 2},
                "min_resolution": (64, 64),
                "average_resolution": (64.0, 64.0),
                "max_resolution": (64, 64),
                "resolutions": {"64x64": 2},
            },
            "relevant_docs_statistics": {
                "num_relevant_docs": 2,
                "min_relevant_docs_per_query": 1,
                "average_relevant_docs_per_query": 1.0,
                "max_relevant_docs_per_query": 1,
                "unique_relevant_docs": 2,
                "num_missing_query_ids": 0,
                "num_missing_corpus_ids": 0,
                "queries_with_all_gold_black_or_white": 0,
            },
            "top_ranked_statistics": None,
        }
    }

    metadata = TaskMetadata(
        type="VideoZeroshotClassification",
        name="MockVideoZeroshotClassification",
        main_score="accuracy",
        **general_args,
    )
    metadata.modalities = ["video", "text"]
    metadata.category = "v2c"

    def load_data(self, **kwargs: Any):
        from datasets import Video

        mock_videos = create_mock_video_bytes(self.np_rng)
        labels = np.array([0, 1])

        self.dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "video": mock_videos,
                        "label": labels,
                    }
                ),
            }
        )
        self.dataset = self.dataset.cast_column("video", Video())
        super().load_data()

    def get_candidate_labels(self) -> list[str]:  # noqa: PLR6301
        return ["This is video type 0", "This is video type 1"]


class MockVideoAudioZeroshotClassificationTask(AbsTaskZeroShotClassification):
    input_column_name = ("video", "audio")
    label_column_name = "label"

    expected_stats = {
        "test": {
            "num_samples": 4,
            "num_queries": 2,
            "num_documents": 2,
            "number_of_characters": 52,
            "documents_text_statistics": {
                "total_text_length": 52,
                "min_text_length": 26,
                "average_text_length": 26.0,
                "max_text_length": 26,
                "unique_texts": 2,
            },
            "documents_image_statistics": None,
            "documents_audio_statistics": None,
            "documents_video_statistics": None,
            "queries_text_statistics": None,
            "queries_image_statistics": None,
            "queries_audio_statistics": {
                "total_duration_seconds": 2.0,
                "min_duration_seconds": 1.0,
                "average_duration_seconds": 1.0,
                "max_duration_seconds": 1.0,
                "unique_audios": 2,
                "average_sampling_rate": 16000.0,
                "sampling_rates": {16000: 2},
            },
            "queries_video_statistics": {
                "total_duration_seconds": 2.0,
                "total_frames": 48,
                "min_width": 64,
                "average_width": 64.0,
                "max_width": 64,
                "min_height": 64,
                "average_height": 64.0,
                "max_height": 64,
                "min_duration_seconds": 1.0,
                "average_duration_seconds": 1.0,
                "max_duration_seconds": 1.0,
                "unique_videos": 2,
                "average_fps": 24.0,
                "fps": {24: 2},
                "min_resolution": (64, 64),
                "average_resolution": (64.0, 64.0),
                "max_resolution": (64, 64),
                "resolutions": {"64x64": 2},
            },
            "relevant_docs_statistics": {
                "num_relevant_docs": 2,
                "min_relevant_docs_per_query": 1,
                "average_relevant_docs_per_query": 1.0,
                "max_relevant_docs_per_query": 1,
                "unique_relevant_docs": 2,
                "num_missing_query_ids": 0,
                "num_missing_corpus_ids": 0,
                "queries_with_all_gold_black_or_white": 0,
            },
            "top_ranked_statistics": None,
        }
    }

    metadata = TaskMetadata(
        type="VideoZeroshotClassification",
        name="MockVideoAudioZeroshotClassification",
        main_score="accuracy",
        **general_args,
    )
    metadata.modalities = ["video", "audio", "text"]
    metadata.category = "va2c"

    def load_data(self, **kwargs: Any):
        from datasets import Video

        mock_videos = create_mock_video_bytes(self.np_rng)
        mock_audio = create_mock_audio(self.np_rng)

        labels = np.array([0, 1])

        self.dataset = DatasetDict(
            {
                "test": Dataset.from_dict(
                    {
                        "video": mock_videos,
                        "audio": mock_audio,
                        "label": labels,
                    }
                ),
            }
        )
        self.dataset = self.dataset.cast_column("video", Video())
        self.dataset = self.dataset.cast_column("audio", Audio())
        super().load_data()

    def get_candidate_labels(self) -> list[str]:  # noqa: PLR6301
        return ["This is video audio type 0", "This is video audio type 1"]
