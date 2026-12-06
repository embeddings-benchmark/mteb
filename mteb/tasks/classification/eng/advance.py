from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

_REFERENCE = "https://arxiv.org/abs/2005.08449"
_BIBTEX = r"""
@inproceedings{hu_cross-task_2020,
  author = {Hu, Di and Li, Xuhong and Mou, Lichao and Jin, Pu and Chen, Dong and Jing, Liping and Zhu, Xiaoxiang and Dou, Dejing},
  booktitle = {European Conference on Computer Vision},
  organization = {Springer},
  pages = {68--84},
  title = {Cross-task transfer for geotagged audiovisual aerial scene recognition},
  year = {2020},
}
"""


class ADVANCEImageAudioClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="ADVANCEImageAudioClassification",
        description=(
            "Classify geotagged locations into 13 land-cover scene categories "
            "(e.g., airport, beach, forest, harbour) using paired 512x512 aerial "
            "imagery from Google Earth and field audio recordings from FreeSound."
        ),
        reference=_REFERENCE,
        dataset={
            "path": "mteb/ADVANCE-classification",
            "revision": "b00b53c1f159c63d315219c60e86b95e17a39e0f",
        },
        type="ImageClassification",
        category="ia2c",
        modalities=["image", "audio"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2020-01-01", "2020-08-23"),
        domains=["AudioScene", "Scene"],
        task_subtypes=["Scene recognition", "Environment Sound Classification"],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt="Classify the aerial image and field audio recording into one of 13 land-cover scene categories.",
        is_beta=True,
    )

    input_column_name = ("image", "audio")
    label_column_name: str = "label"
    train_split: str = "test"
    is_cross_validation: bool = True
