from typing import Any

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class ExpressoReadEmotionClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="ExpressoRead",
        description="Multiclass expressive speech style classification. This is a stratfied and downsampled version of the original dataset that contains 40 hours of speech. The original dataset has two subsets - read speech and conversational speech, each having their own set of style labels. This task only includes the read speech subset.",
        reference="https://speechbot.github.io/expresso/",
        dataset={
            "path": "mteb/expresso-read-mini",
            "revision": "cf3bf160c3b18b5e0aa6607d8a724f5e397c2801",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-01-13", "2025-01-13"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Emotion classification"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{nguyen_expresso_2023,
  author = {Nguyen, Tu Anh and Hsu, Wei-Ning and d'Avirro, Antony and Shi, Bowen and Gat, Itai and Fazel-Zarani, Maryam and Remez, Tal and Copet, Jade and Synnaeve, Gabriel and Hassid, Michael and others},
  booktitle = {INTERSPEECH 2023-24th Annual Conference of the International Speech Communication Association},
  pages = {4823--4827},
  title = {Expresso: A Benchmark and Analysis of Discrete Expressive Speech Resynthesis},
  year = {2023},
}
""",
    )

    input_column_name: str = "audio"
    label_column_name: str = "style"


class ExpressoConvEmotionClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="ExpressoConv",
        description="Multiclass expressive speech style classification. This is a stratfied and downsampled version of the original dataset that contains 40 hours of speech. The original dataset has two subsets - read speech and conversational speech, each having their own set of style labels. This task only includes the conversational speech subset.",
        reference="https://speechbot.github.io/expresso/",
        dataset={
            "path": "mteb/expresso-conv-mini",
            "revision": "fcb3c426f790493d4df74a9cf4d3109641e4de26",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-01-13", "2025-01-13"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Emotion classification"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{nguyen_expresso_2023,
  author = {Nguyen, Tu Anh and Hsu, Wei-Ning and d'Avirro, Antony and Shi, Bowen and Gat, Itai and Fazel-Zarani, Maryam and Remez, Tal and Copet, Jade and Synnaeve, Gabriel and Hassid, Michael and others},
  booktitle = {INTERSPEECH 2023-24th Annual Conference of the International Speech Communication Association},
  pages = {4823--4827},
  title = {Expresso: A Benchmark and Analysis of Discrete Expressive Speech Resynthesis},
  year = {2023},
}
""",
        superseded_by="ExpressoConv.v2",
    )

    input_column_name: str = "audio"
    label_column_name: str = "style"


class ExpressoConvEmotionClassificationV2(AbsTaskClassification):
    metadata = TaskMetadata(
        name="ExpressoConv.v2",
        description="Multiclass expressive speech style classification of improvised dialogues between four speakers. This is a downsampled version of the conversational subset of the Expresso dataset. Unlike the previous version, no conversation is in both the train and test split. All four speakers are in both splits.",
        reference="https://speechbot.github.io/expresso/",
        dataset={
            "path": "mteb/expresso-conv-mini",
            "revision": "fcb3c426f790493d4df74a9cf4d3109641e4de26",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="f1",
        date=("2023-08-10", "2023-08-10"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Emotion classification"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{nguyen_expresso_2023,
  author = {Nguyen, Tu Anh and Hsu, Wei-Ning and d'Avirro, Antony and Shi, Bowen and Gat, Itai and Fazel-Zarani, Maryam and Remez, Tal and Copet, Jade and Synnaeve, Gabriel and Hassid, Michael and others},
  booktitle = {INTERSPEECH 2023-24th Annual Conference of the International Speech Communication Association},
  pages = {4823--4827},
  title = {Expresso: A Benchmark and Analysis of Discrete Expressive Speech Resynthesis},
  year = {2023},
}
""",
        adapted_from=["ExpressoConv"],
    )

    input_column_name: str = "audio"
    label_column_name: str = "style"

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        from datasets import DatasetDict, concatenate_datasets
        from sklearn.model_selection import StratifiedGroupKFold

        ds = concatenate_datasets(
            [self.dataset[split] for split in ("train", "dev", "test")]
        )
        # ids are [conversation]-[speaker]_[style]_[segment]
        conversations = [i.rsplit("-", 1)[0] for i in ds["id"]]
        train_idx, test_idx = next(
            StratifiedGroupKFold(n_splits=2).split(
                conversations, ds["style"], conversations
            )
        )
        self.dataset = DatasetDict(
            {"train": ds.select(train_idx), "test": ds.select(test_idx)}
        )
