from typing import Any

from mteb.abstasks import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.tasks.classification.eng._camerabench import (
    REVISION,
    ROTATION,
    probe_splits,
)


class CameraBenchRotationSingleTagProbe(AbsTaskClassification):
    metadata = TaskMetadata(
        name="CameraBenchRotationSingleTagProbe",
        description=(
            "Classifying the camera rotation in a video clip (pan-left, pan-right, tilt-up, tilt-down, "
            "roll-CW, roll-CCW) from the public CameraBench release (GIF previews). Expert labels; only "
            "clips with exactly one rotation tag are kept (334 of 373 clips with any rotation tag), so "
            "compound moves such as pan plus tilt are excluded. The release has a test split only, so train "
            "and test are split here by source video (a fixed hash, 40% / 60%) so that clips of one video "
            "never fall on both sides. Training is class-balanced while the test set keeps natural class "
            "frequencies, so the main score is balanced accuracy (macro recall, chance 1/6)."
        ),
        reference="https://arxiv.org/abs/2504.15376",
        dataset={
            "path": "syCen/CameraBench",
            "revision": REVISION,
        },
        type="VideoClassification",
        category="v2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="recall",
        date=("2025-04-21", "2025-04-21"),
        domains=["Web", "Entertainment"],
        task_subtypes=["Activity recognition"],
        license="cc-by-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["video"],
        sample_creation="found",
        bibtex_citation=r"""
@misc{lin_understanding_2025,
  archiveprefix = {arXiv},
  author = {Lin, Zhiqiu and Cen, Siyuan and Jiang, Daniel and Karhade, Jay and Wang, Hewei and Mitra, Chancharik and Ling, Tiffany and Huang, Yuhan and Liu, Sifan and Chen, Mingyu and Zawar, Rushikesh and Bai, Xue and Du, Yilun and Gan, Chuang and Ramanan, Deva},
  eprint = {2504.15376},
  primaryclass = {cs.CV},
  title = {Towards Understanding Camera Motions in Any Video},
  url = {https://arxiv.org/abs/2504.15376},
  year = {2025},
}
""",
        is_beta=True,
    )
    max_fraction_of_documents_to_embed = None
    input_column_name = "video"
    label_column_name: str = "label"

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = probe_splits(self.dataset["test"], ROTATION, multilabel=False)
