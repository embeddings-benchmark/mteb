from __future__ import annotations

from typing import TYPE_CHECKING, Any

from datasets import Audio

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

if TYPE_CHECKING:
    from datasets import Dataset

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
_DESCRIPTION = (
    "ADVANCE pairs geotagged field recordings sourced from FreeSound with "
    "co-located 512x512 aerial imagery extracted from Google Earth; every "
    "location contributes exactly one image and one recording, giving "
    "instance-level cross-modal ground truth across 5,075 locations spanning "
    "13 land-cover scene categories. Note: at original resolution this "
    "dataset is ~6.7GB. "
)


def _enable_audio_decoding(dataset: Dataset) -> Dataset:
    """Decode encoded audio in ADVANCE before MTEB statistics and encoding."""
    audio_feature = dataset.features.get("audio")
    if isinstance(audio_feature, Audio) and not audio_feature.decode:
        return dataset.cast_column(
            "audio",
            Audio(
                sampling_rate=audio_feature.sampling_rate,
                decode=True,
                num_channels=audio_feature.num_channels,
                stream_index=audio_feature.stream_index,
                id=audio_feature.id,
            ),
        )
    return dataset


class ADVANCEA2IRetrieval(AbsTaskRetrieval):
    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Enable decoded audio for ADVANCE query and corpus datasets."""
        for splits in self.dataset.values():
            for split_data in splits.values():
                split_data["queries"] = _enable_audio_decoding(split_data["queries"])
                split_data["corpus"] = _enable_audio_decoding(split_data["corpus"])

    metadata = TaskMetadata(
        name="ADVANCEA2IRetrieval",
        description=_DESCRIPTION
        + "Queries are field recordings and the corpus contains the aerial "
        "images; the goal is to retrieve the image of the location where "
        "the recording was made.",
        reference=_REFERENCE,
        dataset={
            "path": "mteb/ADVANCE-A2I",
            "revision": "e6b08980900df40f4935b6a4aca93ac51d7a2381",
        },
        type="Any2AnyRetrieval",
        category="a2i",
        modalities=["audio", "image"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2020-01-01", "2020-08-23"),
        domains=["AudioScene", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Retrieve the aerial image of the location where this field recording was made."
        },
    )


class ADVANCEI2ARetrieval(AbsTaskRetrieval):
    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Enable decoded audio for ADVANCE query and corpus datasets."""
        for splits in self.dataset.values():
            for split_data in splits.values():
                split_data["queries"] = _enable_audio_decoding(split_data["queries"])
                split_data["corpus"] = _enable_audio_decoding(split_data["corpus"])

    metadata = TaskMetadata(
        name="ADVANCEI2ARetrieval",
        description=_DESCRIPTION
        + "Queries are aerial images and the corpus contains the field "
        "recordings; the goal is to retrieve the recording made at the "
        "depicted location.",
        reference=_REFERENCE,
        dataset={
            "path": "mteb/ADVANCE-I2A",
            "revision": "9dc73041a41783e42b24f5e199a972e5d15ed1df",
        },
        type="Any2AnyRetrieval",
        category="i2a",
        modalities=["image", "audio"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2020-01-01", "2020-08-23"),
        domains=["AudioScene", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Retrieve the field recording made at the location shown in this aerial image."
        },
    )
