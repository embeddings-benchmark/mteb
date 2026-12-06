from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

_REFERENCE = "https://arxiv.org/abs/2005.08449"
_BIBTEX = r"""
@article{hu2020crosstask,
  title     = {Cross-Task Transfer for Geotagged Audiovisual Aerial Scene Recognition},
  author    = {Di Hu and Xuhong Li and Lichao Mou and P. Jin and Dong Chen and L. Jing and Xiaoxiang Zhu and D. Dou},
  journal   = {European Conference on Computer Vision},
  year      = {2020},
  doi       = {10.1007/978-3-030-58586-0_5},
  bibSource = {Semantic Scholar https://www.semanticscholar.org/paper/7fabb1ef96d2840834cfaf384408309bafc588d5}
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
