from __future__ import annotations

from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_DATASET = {
    "path": "mteb/MoisesDB",
    "revision": "f7e01cb35b38dddb54475d307235aefcefaeb1ff",
}
_REFERENCE = "https://arxiv.org/abs/2411.19806"
_BIBTEX = r"""
@misc{pereira_moisesdb_2023,
  archiveprefix = {arXiv},
  author = {Pereira, Igor and Ara{\'u}jo, Felipe and Korzeniowski, Filip and Vogl, Richard},
  eprint = {2307.15913},
  primaryclass = {cs.SD},
  title = {Moisesdb: A dataset for source separation beyond 4-stems},
  year = {2023},
}

@inproceedings{riou_zero-shot_2025,
  author = {Riou, Alain and Gagner{\'e}, Antonin and Hadjeres, Ga{\"e}tan and Lattner, Stefan and Peeters, Geoffroy},
  booktitle = {ICASSP 2025 - 2025 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  title = {Zero-shot Musical Stem Retrieval with Joint-Embedding Predictive Architectures},
  year = {2025},
}
"""
_DESCRIPTION = (
    "Musical stem retrieval on MoisesDB, following Riou et al. (ICASSP 2025): the query "
    "is a full-length song with one stem removed (the sum of all its other stems) plus "
    "the name of the missing instrument, and the target is that stem, among the stems of "
    "all songs. MoisesDB has 240 previously unreleased songs by 47 artists, with stems "
    "labeled by producers. Upload errors in the source are left out: a second copy of "
    "one song, two stems uploaded twice within a song (kept once), and the only song "
    "with 2 stems, where each query equals the other stem. That leaves 2,568 stems from "
    "238 songs. "
)

_COMMON: dict[str, Any] = dict(
    reference=_REFERENCE,
    dataset=_DATASET,
    type="Any2AnyRetrieval",
    category="at2a",
    modalities=["audio", "text"],
    eval_splits=["test"],
    eval_langs=["eng-Latn"],
    main_score="recall_at_10",
    date=("2023-07-28", "2023-07-28"),  # MoisesDB release; recording dates not given
    domains=["Music"],
    task_subtypes=["Music Stem Retrieval"],
    license="cc-by-nc-sa-4.0",
    annotations_creators="expert-annotated",
    dialect=[],
    sample_creation="found",
    is_beta=True,
    bibtex_citation=_BIBTEX,
)


class MoisesDBStemInstrumentAT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MoisesDBStemInstrumentAT2ARetrieval",
        description=_DESCRIPTION
        + "In this task the text is the stem's instrument, one of 38 (e.g. 'bass guitar', "
        "'snare drum'); the paper's fine labels.",
        prompt={
            "query": "Given a song with one instrument removed and the name of that instrument, retrieve the missing instrument track."
        },
        **_COMMON,
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        for subset in self.dataset.values():
            for split_data in subset.values():
                split_data["queries"] = split_data["queries"].select_columns(
                    ["id", "audio", "text"]
                )
                split_data["corpus"] = split_data["corpus"].select_columns(
                    ["id", "audio"]
                )


class MoisesDBStemCategoryAT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MoisesDBStemCategoryAT2ARetrieval",
        description=_DESCRIPTION
        + "In this task the text is the stem's category, one of 11 (e.g. 'bass', "
        "'drums'); the paper's coarse labels.",
        prompt={
            "query": "Given a song with one instrument removed and the category of that instrument, retrieve the missing instrument track."
        },
        **_COMMON,
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        for subset in self.dataset.values():
            for split_data in subset.values():
                split_data["queries"] = (
                    split_data["queries"]
                    .remove_columns("text")
                    .rename_column("category", "text")
                    .select_columns(["id", "audio", "text"])
                )
                split_data["corpus"] = split_data["corpus"].select_columns(
                    ["id", "audio"]
                )
