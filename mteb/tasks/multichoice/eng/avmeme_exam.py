from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata


class AVMemeExamVideoCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamVideoCentricQA",
        description="AVMeme-Exam is an audio-visual meme understanding benchmark testing models on humor, emotion, and cultural knowledge in meme videos. Each example pairs a video with a question and multiple candidate answers. The task is formulated as multiple-choice retrieval: given the (video, question) pair, retrieve the correct candidate. Used the `full`/`test` split (~900 examples).",
        reference="https://doi.org/10.52202/087202-0544",
        dataset={
            "path": "mteb/AVMeme-Exam",
            "revision": "7070d1979d9a4943dd49b2e72858eb1e54f6bd5b",
        },
        type="VideoCentricQA",
        category="vt2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2026-01-25", "2026-01-25"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Question answering"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["video", "text"],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=r"""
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
""",
    )

    def load_data(self, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        for split in self.metadata.eval_splits:
            ds = load_dataset(
                self.metadata.dataset["path"],
                revision=self.metadata.dataset["revision"],
                split=split,
            )
            ds = ds.add_column("id", [f"q{i}" for i in range(len(ds))])

            queries = ds.select_columns(["id", "question", "video"]).rename_column(
                "question", "text"
            )

            corpus_rows: list[dict] = []
            relevant_docs: dict[str, dict[str, int]] = {}
            top_ranked: dict[str, list[str]] = {}
            for row in ds.select_columns(["id", "candidates", "answer"]):
                qid = row["id"]
                answer = row["answer"]
                top_ranked[qid] = []
                for j, candidate in enumerate(row["candidates"]):
                    doc_id = f"{qid}_c{j}"
                    corpus_rows.append({"id": doc_id, "text": candidate})
                    top_ranked[qid].append(doc_id)
                    if candidate == answer:
                        relevant_docs[qid] = {doc_id: 1}

            corpus = Dataset.from_list(corpus_rows)
            self.dataset["default"][split] = RetrievalSplitData(
                queries=queries,
                corpus=corpus,
                relevant_docs=relevant_docs,
                top_ranked=top_ranked,
            )
        self.data_loaded = True


class AVMemeExamVideoAudioCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVMemeExamVideoAudioCentricQA",
        description="AVMeme-Exam is an audio-visual meme understanding benchmark testing models on humor, emotion, and cultural knowledge in meme videos. Each example pairs a video with audio and a question and multiple candidate answers. The task is formulated as multiple-choice retrieval: given the (video, audio, question) tuple, retrieve the correct candidate. Used the `full`/`test` split (~900 examples).",
        reference="https://doi.org/10.52202/087202-0544",
        dataset={
            "path": "mteb/AVMeme-Exam",
            "revision": "7070d1979d9a4943dd49b2e72858eb1e54f6bd5b",
        },
        type="VideoCentricQA",
        category="vat2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2026-01-25", "2026-01-25"),
        domains=["Entertainment", "Social", "Web"],
        task_subtypes=["Question answering"],
        license="https://huggingface.co/datasets/naplab/AVMeme-Exam#license",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["video", "audio", "text"],
        sample_creation="found",
        is_beta=True,
        bibtex_citation=r"""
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
""",
    )

    def load_data(self, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        for split in self.metadata.eval_splits:
            ds = load_dataset(
                self.metadata.dataset["path"],
                revision=self.metadata.dataset["revision"],
                split=split,
            )
            ds = ds.add_column("id", [f"q{i}" for i in range(len(ds))])

            queries = ds.select_columns(
                ["id", "question", "video", "audio"]
            ).rename_column("question", "text")

            corpus_rows: list[dict] = []
            relevant_docs: dict[str, dict[str, int]] = {}
            top_ranked: dict[str, list[str]] = {}
            for row in ds.select_columns(["id", "candidates", "answer"]):
                qid = row["id"]
                answer = row["answer"]
                top_ranked[qid] = []
                for j, candidate in enumerate(row["candidates"]):
                    doc_id = f"{qid}_c{j}"
                    corpus_rows.append({"id": doc_id, "text": candidate})
                    top_ranked[qid].append(doc_id)
                    if candidate == answer:
                        relevant_docs[qid] = {doc_id: 1}

            corpus = Dataset.from_list(corpus_rows)
            self.dataset["default"][split] = RetrievalSplitData(
                queries=queries,
                corpus=corpus,
                relevant_docs=relevant_docs,
                top_ranked=top_ranked,
            )
        self.data_loaded = True
