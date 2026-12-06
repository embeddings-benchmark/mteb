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
            "MIAO (Multimodal Image-Audio Onomatopoeia) pairs "
            "FSD50K sound-event audio clips with human-drawn "
            "onomatopoeic illustrations. It contains 50 sound-event "
            "classes. Each example consists of an audio clip and "
            "its corresponding onomatopoeic illustration. The goal "
            "is to classify the depicted and heard sound event into "
            "one of the 50 sound-event categories using both "
            "modalities jointly."
        ),
        reference=_REFERENCE,
        dataset={
            "path": "mteb/MIAO-IA2C",
            "revision": "fadb297c0b4a65f5c87a945abcfef12e6fcd598b",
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
        license="other",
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
