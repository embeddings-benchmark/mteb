from __future__ import annotations

from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_MAX_SECONDS = 180
# This 10-minute file is cut short, and some FFmpeg versions fail to open it.
_BROKEN_VIDEO_ID = "osama_bin_laden_is_dead_obama_speech_at_white_house/df9176364d95bda36fced3537e44b838cb548e78.flv"


class VCDBCoreRetrieval(AbsTaskRetrieval):
    """Retrieve core videos with a human-annotated copied segment in common."""

    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="VCDBCoreRetrieval",
        description=(
            "Core-only video copy-detection retrieval derived from the VCDB partial "
            "copy detection dataset. All 528 core videos are both queries and corpus "
            "items; the remaining core videos act as implicit distractors for each "
            "query. The original temporal annotations are collapsed into 5,610 "
            "unique symmetric video-level relationships (11,220 directed qrels). "
            "The separate VCDB 100K-video background collection is not included."
        ),
        reference="https://doi.org/10.1007/978-3-319-10590-1_24",
        dataset={
            "path": "pranitchawla/VCDB-Core",
            "revision": "61bcc06abffe00cf1f6db50326bbba7f62094dc8",
        },
        type="Any2AnyRetrieval",
        category="v2v",
        modalities=["video"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="map_at_10",
        date=("2014-01-01", "2014-12-31"),
        domains=["Web"],
        task_subtypes=["Duplicate Detection"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{jiang_vcdb_2014,
  author = {Jiang, Yu-Gang and Jiang, Yudong and Wang, Jiajun},
  booktitle = {Computer Vision -- ECCV 2014},
  pages = {357--371},
  publisher = {Springer},
  title = {VCDB: A Large-Scale Database for Partial Copy Detection in Videos},
  year = {2014},
}
""",
        prompt={
            "query": (
                "Retrieve another video that contains a copied segment in common "
                "with this video."
            )
        },
    )


class VCDBCoreAudioVideoRetrieval(AbsTaskRetrieval):
    """Retrieve core audio-video items with a copied segment in common."""

    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="VCDBCoreAudioVideoRetrieval",
        description=(
            "Joint audio-video retrieval derived from the VCDB core video "
            "copy-detection dataset. Audio is available for 527 of the 528 core "
            "videos; the one video without an audio stream is excluded. The human "
            "temporal video annotations are collapsed into 5,584 unique symmetric "
            "relationships (11,168 directed qrels). Audio is paired with the "
            "annotated video content as an additional retrieval signal rather than "
            "being judged independently. The separate VCDB 100K-video background "
            "collection is not included."
        ),
        reference="https://doi.org/10.1007/978-3-319-10590-1_24",
        dataset={
            "path": "pranitchawla/VCDB-Core-AudioVideo",
            "revision": "bbe7611e17dab01c7f937b858ae15c5cb979e94f",
        },
        type="Any2AnyRetrieval",
        category="va2va",
        modalities=["video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="map_at_10",
        date=("2014-01-01", "2014-12-31"),
        domains=["Web"],
        task_subtypes=["Duplicate Detection"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{jiang_vcdb_2014,
  author = {Jiang, Yu-Gang and Jiang, Yudong and Wang, Jiajun},
  booktitle = {Computer Vision -- ECCV 2014},
  pages = {357--371},
  publisher = {Springer},
  title = {VCDB: A Large-Scale Database for Partial Copy Detection in Videos},
  year = {2014},
}
""",
        prompt={
            "query": (
                "Retrieve another video and its audio that contain an annotated "
                "copied segment in common with this item."
            )
        },
    )


class VCDBCoreMiniAudioVideoRetrieval(AbsTaskRetrieval):
    """VCDBCoreAudioVideoRetrieval without the videos longer than three minutes."""

    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="VCDBCoreMiniAudioVideoRetrieval",
        description=(
            "Smaller version of VCDBCoreAudioVideoRetrieval: joint audio-video retrieval "
            "of videos that share a copied segment, built from the VCDB core video "
            "copy-detection dataset. It keeps the 341 of 527 videos that are at most "
            "three minutes long, which is 28% of the footage. Queries without another "
            "relevant video among them are dropped, which leaves 336."
        ),
        reference="https://doi.org/10.1007/978-3-319-10590-1_24",
        dataset={
            "path": "pranitchawla/VCDB-Core-AudioVideo",
            "revision": "bbe7611e17dab01c7f937b858ae15c5cb979e94f",
        },
        type="Any2AnyRetrieval",
        category="va2va",
        modalities=["video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="map_at_10",
        date=("2014-01-01", "2014-12-31"),
        domains=["Web"],
        task_subtypes=["Duplicate Detection"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{jiang_vcdb_2014,
  author = {Jiang, Yu-Gang and Jiang, Yudong and Wang, Jiajun},
  booktitle = {Computer Vision -- ECCV 2014},
  pages = {357--371},
  publisher = {Springer},
  title = {VCDB: A Large-Scale Database for Partial Copy Detection in Videos},
  year = {2014},
}
""",
        prompt={
            "query": (
                "Retrieve another video and its audio that contain an annotated "
                "copied segment in common with this item."
            )
        },
        adapted_from=["VCDBCoreAudioVideoRetrieval"],
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        data = self.dataset["default"]["test"]
        corpus = data["corpus"]
        corpus = corpus.select(
            [i for i, doc in enumerate(corpus["id"]) if doc != _BROKEN_VIDEO_ID]
        )
        short = [
            i
            for i, video in enumerate(corpus["video"])
            if video.metadata.duration_seconds <= _MAX_SECONDS
        ]
        data["corpus"] = corpus.select(short)
        kept = set(data["corpus"]["id"])
        data["relevant_docs"] = {
            query_id: relevant
            for query_id, docs in data["relevant_docs"].items()
            if query_id in kept
            and (relevant := {doc: score for doc, score in docs.items() if doc in kept})
        }
        queries = data["queries"]
        data["queries"] = queries.select(
            [i for i, q in enumerate(queries["id"]) if q in data["relevant_docs"]]
        )
