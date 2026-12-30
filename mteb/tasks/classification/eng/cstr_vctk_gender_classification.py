from __future__ import annotations

import numpy as np
from datasets import DatasetDict

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class CSTRVCTKGenderClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="CSTRVCTKGender",
        description="Gender classification from CSTR-VCTK dataset. This is a stratified and downsampled version of the original dataset. The dataset was recorded with 2 different microphones, and this mini version uniformly samples data from the 2 microphone types.",
        reference="https://datashare.ed.ac.uk/handle/10283/3443",
        dataset={
            "path": "mteb/cstr-vctk-gender-mini",
            "revision": "8c7429cbb5c01d9327cff77dad5cbf813ecddc13",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["train"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2019-11-13", "2019-11-13"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Gender Classification"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{yamagishi_cstr_2019,
  author = {Junichi Yamagishi and Christophe Veaux and Kirsten MacDonald},
  title = {CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)},
  url = {https://api.semanticscholar.org/CorpusID:213060286},
  year = {2019},
}
""",
        superseded_by="CSTRVCTKGender.v2",
    )

    input_column_name: str = "audio"
    label_column_name: str = "gender_id"


class CSTRVCTKGenderClassificationV2(AbsTaskClassification):
    metadata = TaskMetadata(
        name="CSTRVCTKGender.v2",
        description="Gender classification from CSTR-VCTK dataset, a stratified and downsampled version of the original dataset recorded with 2 different microphones. Unlike the previous version, which trained and scored on the same clips and speakers, no speaker is in both the train and test split.",
        reference="https://datashare.ed.ac.uk/handle/10283/3443",
        dataset={
            "path": "mteb/cstr-vctk-gender-mini",
            "revision": "8c7429cbb5c01d9327cff77dad5cbf813ecddc13",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2019-11-13", "2019-11-13"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Gender Classification"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{yamagishi_cstr_2019,
  author = {Junichi Yamagishi and Christophe Veaux and Kirsten MacDonald},
  title = {CSTR VCTK Corpus: English Multi-speaker Corpus for CSTR Voice Cloning Toolkit (version 0.92)},
  url = {https://api.semanticscholar.org/CorpusID:213060286},
  year = {2019},
}
""",
        adapted_from=["CSTRVCTKGender"],
    )

    input_column_name: str = "audio"
    label_column_name: str = "gender_id"

    def dataset_transform(self, num_proc: int | None = None) -> None:
        # audio_id is "<speaker>_<utterance>_<microphone>"
        data = self.dataset["train"]
        speakers = np.array([i.split("_")[0] for i in data["audio_id"]])
        labels = np.array(data[self.label_column_name])

        # Half of the speakers of each gender are held out for testing
        rng = np.random.RandomState(self.seed)
        test_speakers: list[str] = []
        for label in np.unique(labels):
            label_speakers = np.unique(speakers[labels == label])
            test_speakers.extend(
                rng.permutation(label_speakers)[: len(label_speakers) // 2]
            )
        is_test = np.isin(speakers, test_speakers)

        self.dataset = DatasetDict(
            {
                "train": data.select(np.flatnonzero(~is_test)),
                "test": data.select(np.flatnonzero(is_test)),
            }
        )
