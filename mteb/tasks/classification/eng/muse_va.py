from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

_REFERENCE = "https://huggingface.co/datasets/jiahaomei/MUSE-VA"
_BIBTEX = r"""
@misc{museva2026,
  author = {Mei, Jiahao and others},
  title = {MUSE-VA: Multimodal MUSic Emotion Dataset with Balanced Valence-Arousal},
  howpublished = {Hugging Face dataset jiahaomei/MUSE-VA},
  year = {2026},
}
"""


class MUSEVAEmotionImageAudioClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="MUSEVAEmotionImageAudioClassification",
        description=(
            "Classify paired music clips and emotion-aligned images from MUSE-VA "
            "into discrete emotion categories."
        ),
        reference=_REFERENCE,
        dataset={
            "path": "mteb/MUSE-VA-classification",
            "revision": "c79687140bd96d3af198a23b269de19b556b9ce9",
        },
        type="ImageClassification",
        category="ia2c",
        modalities=["image", "audio"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-01-01", "2026-07-01"),
        domains=["Music", "Web"],
        task_subtypes=["Emotion classification"],
        license="cc-by-nc-4.0",
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_BIBTEX,
        prompt="Classify the emotion expressed by the paired image and music clip.",
        is_beta=True,
    )

    input_column_name = ("image", "audio")
    label_column_name: str = "label"
    train_split: str = "test"
    is_cross_validation: bool = True
