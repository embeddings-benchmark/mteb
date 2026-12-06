from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

_REFERENCE = "https://huggingface.co/datasets/jiahaomei/MUSE-VA"
_BIBTEX = r"""
@article{museva,
  title   = {MUSE-VA: A Large-Scale Synthetic Multimodal Dataset for Music Emotion Understanding and Generation},
  author  = {Mei, Jiahao and Yuan, Yixuan and Gu, Haoyu and Li, Shimeng and Jin, Leyuan and Wu, Mengyue and Ding, Yue},
  journal = {},
  year    = {2026}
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
            "revision": "d51810532a7cb523880d8a9f1dc3f84574721bb3",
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
