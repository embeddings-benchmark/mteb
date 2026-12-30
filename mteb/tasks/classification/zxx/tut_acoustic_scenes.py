from typing import Any

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TUTAcousticScenesClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TUTAcousticScenes",
        description="TUT Urban Acoustic Scenes 2018 dataset consists of 10-second audio segments from 10 acoustic scenes recorded in six European cities. This is a stratified subsampled version of the original dataset.",
        reference="https://zenodo.org/record/1228142",
        dataset={
            "path": "mteb/tut-acoustic-scenes-mini",
            "revision": "fe74de34b726995a39971faeb83491480ca1886e",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["train"],
        eval_langs=["zxx-Zxxx"],
        main_score="accuracy",
        date=("2018-01-01", "2018-12-31"),
        domains=[
            "AudioScene",
        ],
        task_subtypes=["Environment Sound Classification"],
        license="https://zenodo.org/record/1228142",
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{mesaros_multi-device_2018,
  address = {Tampere, Finland},
  author = {Annamaria Mesaros and Toni Heittola and Tuomas Virtanen},
  booktitle = {Proceedings of the Detection and Classification of Acoustic Scenes and Events 2018 Workshop (DCASE2018)},
  publisher = {Tampere University of Technology},
  title = {A Multi-Device Dataset for Urban Acoustic Scene Classification},
  url = {https://arxiv.org/abs/1807.09840},
  year = {2018},
}
""",
        superseded_by="TUTAcousticScenes.v2",
    )

    input_column_name: str = "audio"
    label_column_name: str = "scene_label"

    is_cross_validation: bool = True
    n_splits: int = 5


class TUTAcousticScenesClassificationV2(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TUTAcousticScenes.v2",
        description="Classification of 10-second audio segments from 10 acoustic scenes recorded in six European cities. This is a stratified subsampled version of the TUT Urban Acoustic Scenes 2018 development dataset. This version corrects the labels, which did not match the audio for 84% of the clips in the previous version, and uses the official train/test partition of the dataset, so no recording location is in both the train and test split.",
        reference="https://zenodo.org/record/1228142",
        dataset={
            "path": "mteb/tut-acoustic-scenes-mini",
            "revision": "fe74de34b726995a39971faeb83491480ca1886e",
        },
        type="AudioClassification",
        category="a2c",
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="accuracy",
        date=("2018-02-01", "2018-03-31"),
        domains=["AudioScene"],
        task_subtypes=["Environment Sound Classification"],
        license="https://zenodo.org/record/1228142",
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["audio"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{mesaros_multi-device_2018,
  address = {Tampere, Finland},
  author = {Annamaria Mesaros and Toni Heittola and Tuomas Virtanen},
  booktitle = {Proceedings of the Detection and Classification of Acoustic Scenes and Events 2018 Workshop (DCASE2018)},
  publisher = {Tampere University of Technology},
  title = {A Multi-Device Dataset for Urban Acoustic Scene Classification},
  url = {https://arxiv.org/abs/1807.09840},
  year = {2018},
}
""",
        adapted_from=["TUTAcousticScenes"],
    )

    input_column_name: str = "audio"
    label_column_name: str = "scene_label"

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        from datasets import Audio, DatasetDict

        ds = self.dataset["train"]
        audio_files = ds.select_columns("audio").cast_column(
            "audio", Audio(decode=False)
        )
        # The `scene_label` and `identifier` columns belong to other clips. File names are
        # [scene label]-[city]-[location id]-[segment id]-[device id].wav
        paths = [path.split("-") for path in audio_files.flatten()["audio.path"]]
        ds = ds.remove_columns(["scene_label", "identifier"])
        ds = ds.add_column("scene_label", [path[0] for path in paths])
        # The official partition (evaluation_setup/fold1_*.txt in the Zenodo record)
        # trains on locations 0-202 and tests on locations 203-285
        is_test = [int(path[2]) >= 203 for path in paths]
        self.dataset = DatasetDict(
            {
                "train": ds.select([i for i, test in enumerate(is_test) if not test]),
                "test": ds.select([i for i, test in enumerate(is_test) if test]),
            }
        )
