from __future__ import annotations

from typing import Any

from datasets import load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_DATASET_PATH = "mteb/AVMeme-Exam"
_DATASET_REVISION = "7070d1979d9a4943dd49b2e72858eb1e54f6bd5b"
_BIBTEX = r"""
@inproceedings{jiang_avmeme_2026,
  author = {Jiang, Xilin and Wang, Qiaolin and Wu, Junkai and He, Xiaomin and Xu, Zhongweiyang and Ma, Yinghao and Piao, Minshuo and Yang, Kaiyi and Zheng, Xiuwen and Shimizu, Riki and Chen, Yicong and Firoozi, Arsalan and Mischler, Gavin and Dindar, Sukru S and Antonello, Richard and He, Linyang and Hsieh, Tsun-An and Fan, Xulin and Wu, Yulun and Ma, Yuesheng and Amballa, Chaitanya and Chen, Weixiong and Hai, Jiarui and Li, Ruisi and Choudhari, Vishal and Han, Cong and Li, Yinghao A and Flinker, Adeen and Elhilali, Mounya and Benetos, Emmanouil and Hasegawa-Johnson, Mark and Roy Choudhury, Romit and Mesgarani, Nima},
  booktitle = {Third Annual Conference on Language Modeling (COLM 2026)},
  collection = {COLM 2026},
  doi = {10.52202/087202-0544},
  pages = {16420–16443},
  publisher = {COLM (Conference on Language Modeling)},
  series = {COLM 2026},
  title = {AVMeme Exam: A Multimodal Multilingual Multicultural Benchmark for LLMs’ Contextual and Cultural Knowledge and Thinking},
  url = {https://doi.org/10.52202/087202-0544},
  year = {2026},
}
"""


def _load_avmeme_exam(
    task: AbsTaskRetrieval,
    query_columns: list[str],
    corpus_columns: list[str],
) -> None:
    """Shared loader for all AVMeme-Exam retrieval directions.

    TODO: Reupload dataset in standard format and remove this custom load_data.
    """
    if task.data_loaded:
        return
    task.dataset = {"default": {}}
    dataset = load_dataset(
        task.metadata.dataset["path"],
        revision=task.metadata.dataset["revision"],
        split=task.metadata.eval_splits[0],
    )
    dataset = dataset.add_column("id", [str(i) for i in range(len(dataset))])

    query = dataset.select_columns(["id"] + query_columns)
    corpus = dataset.select_columns(["id"] + corpus_columns)
    if "summary" in query_columns:
        query = query.rename_column("summary", "text")
    if "summary" in corpus_columns:
        corpus = corpus.rename_column("summary", "text")

    qrels = {str(i): {str(i): 1} for i in range(len(dataset))}
    task.dataset["default"]["test"] = RetrievalSplitData(
        queries=query, corpus=corpus, relevant_docs=qrels, top_ranked=None
    )
    task.data_loaded = True


class AVMemeExamV2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamV2TRetrieval",
        description=(
            "Retrieve the summary that describes a given meme video clip (video "
            "only) from AVMeme-Exam, a multilingual audio-visual meme understanding "
            "benchmark."
            " Used the `full`/`test` split (~900 examples)."
        ),
        reference="https://huggingface.co/datasets/mteb/AVMeme-Exam",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="v2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["video", "text"],
        date=("2025-01-01", "2025-12-31"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Caption Pairing"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Find the summary that describes the following meme video."},
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load_avmeme_exam(self, query_columns=["video"], corpus_columns=["summary"])


class AVMemeExamT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamT2VRetrieval",
        description=(
            "Retrieve the meme video clip (video only) that matches a given summary "
            "from AVMeme-Exam, a multilingual audio-visual meme understanding "
            "benchmark."
            " Used the `full`/`test` split (~900 examples)."
        ),
        reference="https://huggingface.co/datasets/mteb/AVMeme-Exam",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="t2v",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["text", "video"],
        date=("2025-01-01", "2025-12-31"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Caption Pairing"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Find the meme video clip that matches the given summary."},
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load_avmeme_exam(self, query_columns=["summary"], corpus_columns=["video"])


class AVMemeExamVA2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamVA2TRetrieval",
        description=(
            "Retrieve the summary that describes a given meme video+audio clip "
            "from AVMeme-Exam, a multilingual audio-visual meme understanding "
            "benchmark."
            " Used the `full`/`test` split (~900 examples)."
        ),
        reference="https://huggingface.co/datasets/mteb/AVMeme-Exam",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="va2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["audio", "video", "text"],
        date=("2025-01-01", "2025-12-31"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Caption Pairing"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Find the summary that describes the following meme video."},
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load_avmeme_exam(
            self, query_columns=["video", "audio"], corpus_columns=["summary"]
        )


class AVMemeExamT2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamT2VARetrieval",
        description=(
            "Retrieve the meme video+audio clip that matches a given summary "
            "from AVMeme-Exam, a multilingual audio-visual meme understanding "
            "benchmark."
            " Used the `full`/`test` split (~900 examples)."
        ),
        reference="https://huggingface.co/datasets/mteb/AVMeme-Exam",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="t2va",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["text", "audio", "video"],
        date=("2025-01-01", "2025-12-31"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Caption Pairing"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Find the meme video clip that matches the given summary."},
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load_avmeme_exam(
            self, query_columns=["summary"], corpus_columns=["video", "audio"]
        )


class AVMemeExamV2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamV2ARetrieval",
        description=(
            "Retrieve the audio track that matches a given meme video clip (video "
            "only) from AVMeme-Exam. Tests cross-modal alignment between meme visual "
            "content and its paired audio."
            " Used the `full`/`test` split (~900 examples)."
        ),
        reference="https://huggingface.co/datasets/mteb/AVMeme-Exam",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="v2a",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["video", "audio"],
        date=("2025-01-01", "2025-12-31"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Find the audio that corresponds to the following meme video."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load_avmeme_exam(self, query_columns=["video"], corpus_columns=["audio"])


class AVMemeExamA2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamA2VRetrieval",
        description=(
            "Retrieve the meme video clip that matches a given audio track from "
            "AVMeme-Exam. Tests cross-modal alignment between meme audio and its "
            "paired visual content."
            " Used the `full`/`test` split (~900 examples)."
        ),
        reference="https://huggingface.co/datasets/mteb/AVMeme-Exam",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="a2v",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["audio", "video"],
        date=("2025-01-01", "2025-12-31"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Find the meme video that corresponds to the following audio."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load_avmeme_exam(self, query_columns=["audio"], corpus_columns=["video"])


class AVMemeExamVT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamVT2ARetrieval",
        description=(
            "Retrieve the audio track that matches a given meme video clip and its "
            "summary from AVMeme-Exam, a multilingual audio-visual meme understanding "
            "benchmark."
            " Used the `full`/`test` split (~900 examples)."
        ),
        reference="https://huggingface.co/datasets/mteb/AVMeme-Exam",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="vt2a",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["video", "text", "audio"],
        date=("2025-01-01", "2025-12-31"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Find the audio that corresponds to the following meme video and its description."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load_avmeme_exam(
            self, query_columns=["video", "summary"], corpus_columns=["audio"]
        )


class AVMemeExamAT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamAT2VRetrieval",
        description=(
            "Retrieve the meme video clip that matches a given audio track and its "
            "summary from AVMeme-Exam, a multilingual audio-visual meme understanding "
            "benchmark."
            " Used the `full`/`test` split (~900 examples)."
        ),
        reference="https://huggingface.co/datasets/mteb/AVMeme-Exam",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyRetrieval",
        category="at2v",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["audio", "text", "video"],
        date=("2025-01-01", "2025-12-31"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={
            "query": "Find the meme video that corresponds to the following audio and its description."
        },
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load_avmeme_exam(
            self, query_columns=["audio", "summary"], corpus_columns=["video"]
        )
