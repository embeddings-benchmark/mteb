from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

_REFERENCE = "https://arxiv.org/abs/2605.17509"

_BIBTEX = r"""
@article{imoto_audio-image_2026,
  author = {Imoto, Keisuke and Kojima, Yamato and Tsuchiya, Takao},
  journal = {arXiv preprint arXiv:2605.17509},
  title = {Audio-Image Cross-Modal Retrieval with Onomatopoeic Images},
  year = {2026},
}
"""


class MIAOImageAudioClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="MIAOImageAudioClassification",
        description=(
            "MIAO pairs FSD50K sound-event audio with human-drawn "
            "onomatopoeic images in 50 classes. This task uses 599 "
            "unique pairs from the release after removing a duplicate "
            "audio recording. The paper reports 850 pairs from 17 "
            "illustrators; the release has 900 images from 18, while "
            "this task uses data from 12 illustrators. Evaluation uses "
            "random 5-fold cross-validation, so illustrators may appear "
            "in both training and test folds. Unlike the paper's "
            "illustrator-disjoint split, it does not test generalization "
            "to unseen illustrators. Audio is CC0. Images are for research "
            "use only; commercial use requires a separate paid license. "
            "See the source license for the required image copyright and "
            "permission notice."
        ),
        reference=_REFERENCE,
        dataset={
            "path": "mteb/MIAO-IA2C",
            "revision": "43c070c5116b5351f87bc4d0f7e69260c9cedfd2",
        },
        type="ImageClassification",
        category="ia2c",
        modalities=["image", "audio"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-01-01", "2026-05-17"),
        domains=["AudioScene", "Web"],
        task_subtypes=[
            "Environment Sound Classification",
        ],
        license="https://huggingface.co/datasets/KeisukeImoto/MIAO/blob/main/LICENSE",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_BIBTEX,
        prompt=(
            "Classify the sound event using the provided "
            "onomatopoeic image and audio recording."
        ),
        is_beta=True,
    )

    input_column_name = ("image", "audio")
    label_column_name = "label"
    train_split = "test"
    is_cross_validation = True
