from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Any

import datasets
from datasets import DatasetDict

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

if TYPE_CHECKING:
    from datasets import Dataset


class TurkicClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TurkicClassification",
        description="A dataset of news classification in three Turkic languages.",
        dataset={
            "path": "Electrotubbie/classification_Turkic_languages",
            "revision": "db1a67c1bdd54fbb8536af026dc8596f00f9c41d",
        },
        reference="https://huggingface.co/datasets/Electrotubbie/classification_Turkic_languages/",
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["train"],
        eval_langs={
            "ky": ["kir-Cyrl"],
            "kk": ["kaz-Cyrl"],
            "ba": ["bak-Cyrl"],
        },
        main_score="accuracy",
        date=("2023-02-16", "2023-09-03"),
        domains=["News", "Written"],
        task_subtypes=["Topic classification"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        superseded_by="TurkicClassification.v2",
    )

    def transform_data(self, dataset: Dataset, lang: str | None) -> Dataset:
        dataset_lang = DatasetDict()
        label_count = Counter(dataset["train"]["label"])
        dataset_lang["train"] = dataset["train"].filter(
            lambda example: (
                example["lang"] == lang and label_count[example["label"]] >= 20
            )
        )
        dataset_lang = self.stratified_subsampling(
            dataset_lang, seed=self.seed, splits=["train"]
        )
        return dataset_lang["train"]

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Load dataset from HuggingFace hub"""
        if self.data_loaded:
            return
        dataset = {}
        full_dataset = datasets.load_dataset(**self.metadata.dataset)
        full_dataset = full_dataset.rename_columns(
            {"processed_text": "text", "category": "label"}
        )
        for lang in self.hf_subsets:
            dataset[lang] = DatasetDict()
            filtered_dataset = self.transform_data(full_dataset, lang)

            dataset[lang]["train"] = filtered_dataset

        self.dataset = dataset
        self.dataset_transform()
        self.data_loaded = True


class TurkicClassificationV2(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TurkicClassification.v2",
        description="A dataset of news classification in Kazakh and Kyrgyz. This version uses cross-validation, as the dataset only has a train split and the previous version also scored the rows it trained on. It also removes repeated texts, labels with less than 0.5% of the rows and Bashkir, where 69% of the rows in the previous version have the same label, and uses F1 as the main score. For details, see [issue](https://github.com/embeddings-benchmark/mteb/issues/6156)",
        dataset={
            "path": "Electrotubbie/classification_Turkic_languages",
            "revision": "db1a67c1bdd54fbb8536af026dc8596f00f9c41d",
        },
        reference="https://huggingface.co/datasets/Electrotubbie/classification_Turkic_languages/",
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["train"],
        eval_langs={
            "ky": ["kir-Cyrl"],
            "kk": ["kaz-Cyrl"],
        },
        main_score="f1",
        date=("2016-03-15", "2023-11-16"),
        domains=["News", "Written"],
        task_subtypes=["Topic classification"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        adapted_from=["TurkicClassification"],
    )

    is_cross_validation: bool = True

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Load dataset from HuggingFace hub"""
        if self.data_loaded:
            return
        full_dataset = datasets.load_dataset(**self.metadata.dataset)[
            "train"
        ].rename_columns({"processed_text": "text", "category": "label"})
        self.dataset = {
            lang: self._select_language(full_dataset, lang) for lang in self.hf_subsets
        }
        self.data_loaded = True

    def _select_language(self, dataset: Dataset, lang: str) -> DatasetDict:
        dataset = dataset.filter(lambda example: example["lang"] == lang)

        # Keep the first of each repeated text, and none if its labels disagree
        labels_per_text: dict[str, set[str]] = {}
        first_idx: dict[str, int] = {}
        for i, (text, label) in enumerate(
            zip(dataset["text"], dataset["label"], strict=True)
        ):
            labels_per_text.setdefault(text, set()).add(label)
            first_idx.setdefault(text, i)
        dataset = dataset.select(
            [i for text, i in first_idx.items() if len(labels_per_text[text]) == 1]
        )

        # Rarer labels would have fewer than 10 rows left after subsampling
        label_count = Counter(dataset["label"])
        min_count = 0.005 * len(dataset)
        dataset = dataset.filter(
            lambda example: label_count[example["label"]] >= min_count
        )
        return self.stratified_subsampling(
            DatasetDict({"train": dataset}), seed=self.seed, splits=["train"]
        )
