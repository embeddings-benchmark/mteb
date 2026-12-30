from __future__ import annotations

from collections import defaultdict
from typing import Any

from datasets import Dataset, load_dataset

from mteb.abstasks import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata


def _load_data(
    path: str,
    splits: list[str],
    revision: str | None = None,
    subtask: str = "Count",
) -> dict[str, RetrievalSplitData]:
    corpus = {}
    queries = {}
    relevant_docs = {}
    top_ranked = defaultdict(lambda: defaultdict(list))

    dataset = load_dataset(
        path,
        revision=revision,
    )
    dataset = dataset.filter(lambda example: example["task"] == subtask)
    for split in splits:
        split_dataset = dataset[split]

        split_dataset = split_dataset.map(
            transform_choices,
            remove_columns=[
                "idx",
                "type",
                "filename",
                "source",
                "source_dataset",
                "source_filename",
                "target_class",
                "target_size",
                "bbox",
                "prompt",
            ],
        )

        queries[split] = split_dataset.map(
            lambda x, idx, split=split: {
                "id": f"query-{split}-{idx}",
                "text": x["question"],
                "modality": "image,text",
            },
            with_indices=True,
            remove_columns=["answer", "choices", "task"],
        )

        corpus_element = []
        corpus_to_id = {}
        relevant_docs[split] = {}

        for idx, entry in enumerate(split_dataset):
            choices = entry["choices"]
            answer = choices[entry["answer"]]

            query_id = f"query-{split}-{idx}"

            for choice in choices:
                if choice not in corpus_to_id:
                    corpus_id = len(corpus_element)
                    corpus_element.append(choice)
                    corpus_to_id[choice] = f"corpus-{split}-{corpus_id}"

                is_relevant = 1 if choice == answer else 0
                if query_id not in relevant_docs[split]:
                    relevant_docs[split][query_id] = {}
                relevant_docs[split][query_id][corpus_to_id[choice]] = is_relevant
            corpus_ids = [corpus_id for _, corpus_id in corpus_to_id.items()]
            docs = [doc for doc, _ in corpus_to_id.items()]
        corpus_records = []
        for corpus_id, doc in zip(corpus_ids, docs, strict=True):
            corpus_records.append({"id": corpus_id, "text": doc, "modality": "text"})
        corpus[split] = Dataset.from_list(corpus_records)

        for query_id, relevant in relevant_docs[split].items():
            for corpus_id in relevant:
                top_ranked[split][query_id].append(corpus_id)

    return {
        split: RetrievalSplitData(
            corpus=corpus[split],
            queries=queries[split],
            relevant_docs=relevant_docs[split],
            top_ranked=top_ranked[split],
        )
        for split in splits
    }


def transform_choices(example: dict[str, Any]) -> dict[str, Any]:
    mapping = {"(A)": 0, "(B)": 1, "(C)": 2, "(D)": 3, "(E)": 4, "(F)": 5}
    example["answer"] = mapping[example["answer"]]
    return example


class CVBenchCount(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CVBenchCount",
        description="count the number of objects in the image.",
        reference="https://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html",
        dataset={
            "path": "mteb/CV-Bench",
            "revision": "9926abb226c15b55dd8cce8c91cac1abf2326a61",
        },
        type="VisionCentricQA",
        category="it2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2024-01-01", "2024-06-24"),
        domains=["Academic"],
        task_subtypes=["Question answering"],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["image", "text"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{tong_cambrian-1_2024,
  archiveprefix = {arXiv},
  author = {Peter Tong and Ellis Brown and Penghao Wu and Sanghyun Woo and Adithya Iyer and Sai Charitha Akula and Shusheng Yang and Jihan Yang and Manoj Middepogu and Ziteng Wang and Xichen Pan and Rob Fergus and Yann LeCun and Saining Xie},
  booktitle = {NeurIPS},
  eprint = {2406.16860},
  title = {Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs},
  url = {http://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html},
  year = {2024},
}
""",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = {
            "default": _load_data(
                path=self.metadata.dataset["path"],
                splits=self.metadata.eval_splits,
                revision=self.metadata.dataset["revision"],
                subtask="Count",
            )
        }
        self.data_loaded = True


class CVBenchRelation(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CVBenchRelation",
        description="decide the relation of the objects in the image.",
        reference="https://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html",
        dataset={
            "path": "mteb/CV-Bench",
            "revision": "9926abb226c15b55dd8cce8c91cac1abf2326a61",
        },
        type="VisionCentricQA",
        category="it2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2024-01-01", "2024-06-24"),
        domains=["Academic"],
        task_subtypes=["Question answering"],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{tong_cambrian-1_2024,
  archiveprefix = {arXiv},
  author = {Peter Tong and Ellis Brown and Penghao Wu and Sanghyun Woo and Adithya Iyer and Sai Charitha Akula and Shusheng Yang and Jihan Yang and Manoj Middepogu and Ziteng Wang and Xichen Pan and Rob Fergus and Yann LeCun and Saining Xie},
  booktitle = {NeurIPS},
  eprint = {2406.16860},
  title = {Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs},
  url = {http://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html},
  year = {2024},
}
""",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = {
            "default": _load_data(
                path=self.metadata.dataset["path"],
                splits=self.metadata.eval_splits,
                revision=self.metadata.dataset["revision"],
                subtask="Relation",
            )
        }
        self.data_loaded = True


class CVBenchDepth(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CVBenchDepth",
        description="judge the depth of the objects in the image with similarity matching.",
        reference="https://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html",
        dataset={
            "path": "mteb/CV-Bench",
            "revision": "9926abb226c15b55dd8cce8c91cac1abf2326a61",
        },
        type="VisionCentricQA",
        category="it2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2024-01-01", "2024-06-24"),
        domains=["Academic"],
        task_subtypes=["Question answering"],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{tong_cambrian-1_2024,
  archiveprefix = {arXiv},
  author = {Peter Tong and Ellis Brown and Penghao Wu and Sanghyun Woo and Adithya Iyer and Sai Charitha Akula and Shusheng Yang and Jihan Yang and Manoj Middepogu and Ziteng Wang and Xichen Pan and Rob Fergus and Yann LeCun and Saining Xie},
  booktitle = {NeurIPS},
  eprint = {2406.16860},
  title = {Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs},
  url = {http://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html},
  year = {2024},
}
""",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = {
            "default": _load_data(
                path=self.metadata.dataset["path"],
                splits=self.metadata.eval_splits,
                revision=self.metadata.dataset["revision"],
                subtask="Depth",
            )
        }
        self.data_loaded = True


class CVBenchDistance(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CVBenchDistance",
        description="judge the distance of the objects in the image with similarity matching.",
        reference="https://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html",
        dataset={
            "path": "mteb/CV-Bench",
            "revision": "9926abb226c15b55dd8cce8c91cac1abf2326a61",
        },
        type="VisionCentricQA",
        category="it2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2024-01-01", "2024-06-24"),
        domains=["Academic"],
        task_subtypes=["Question answering"],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{tong_cambrian-1_2024,
  archiveprefix = {arXiv},
  author = {Peter Tong and Ellis Brown and Penghao Wu and Sanghyun Woo and Adithya Iyer and Sai Charitha Akula and Shusheng Yang and Jihan Yang and Manoj Middepogu and Ziteng Wang and Xichen Pan and Rob Fergus and Yann LeCun and Saining Xie},
  booktitle = {NeurIPS},
  eprint = {2406.16860},
  title = {Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs},
  url = {http://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html},
  year = {2024},
}
""",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = {
            "default": _load_data(
                path=self.metadata.dataset["path"],
                splits=self.metadata.eval_splits,
                revision=self.metadata.dataset["revision"],
                subtask="Distance",
            )
        }
        self.data_loaded = True
