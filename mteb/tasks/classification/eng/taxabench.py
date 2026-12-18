from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

_REFERENCE = "https://arxiv.org/abs/2411.00683"
_BIBTEX = r"""
@inproceedings{sastry_taxabind_2025,
  title = {Taxabind: A unified embedding space for ecological applications},
  author = {Sastry, Srikumar and Khanal, Subash and Dhakal, Aayush and Ahmad, Adeel and Jacobs, Nathan},
  booktitle = {2025 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  pages = {1765--1774},
  year = {2025},
  organization = {IEEE},
}
"""


class TaxaBenchImageAudioClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TaxaBenchImageAudioClassification",
        description=(
            "Fine-grained species classification using paired ground-level species "
            "photographs and wildlife audio recordings from TaxaBench-8k. Uses the "
            "most frequent classes, selected to retain about 2,000 examples."
        ),
        reference=_REFERENCE,
        dataset={
            "path": "mteb/TaxaBench-2k-classification",
            "revision": "84fa8347ad20a8fa9adf8a2782279afa1fff58e8",
        },
        type="ImageClassification",
        category="ia2c",
        modalities=["image", "audio"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        # Range of the underlying iNaturalist observation dates.
        date=("1992-10-18", "2024-04-13"),
        domains=["Bioacoustics", "Nature", "Encyclopaedic"],
        task_subtypes=["Species Classification"],
        license="mit",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt="Classify the species shown in the image and heard in the audio recording.",
        is_beta=True,
    )

    input_column_name = ("image", "audio")
    label_column_name: str = "label"
    train_split: str = "test"
    is_cross_validation: bool = True
