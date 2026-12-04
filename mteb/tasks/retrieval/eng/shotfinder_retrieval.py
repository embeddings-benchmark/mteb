from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_FACTORS = {"Color": "Color Description", "Style": "Style Description"}


class ShotFinderStyleColourRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ShotFinderStyleColourRetrieval",
        description=(
            "Retrieve the keyframe of a YouTube video from a description of its content plus a "
            "description of its colour grading or visual style. ShotFinder was built for open-web shot "
            "search; here the 410 colour and style queries (210 colour, 200 style) are ranked against a "
            "closed pool of all 1,210 keyframes of the benchmark."
        ),
        reference="https://arxiv.org/abs/2601.23232",
        dataset={
            "path": "Kirito-Lab/ShotFinder",
            "revision": "8249d0c59f9a1e28dc81cf7902666cf3d1681449",
        },
        type="Any2AnyRetrieval",
        category="t2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["text", "image"],
        date=("2026-01-30", "2026-01-30"),
        domains=["Web", "Entertainment"],
        task_subtypes=["Caption Pairing"],
        license="apache-2.0",  # the keyframes come from YouTube videos
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="LM-generated and verified",
        bibtex_citation=r"""
@misc{yu_shotfinder_2026,
  archiveprefix = {arXiv},
  author = {Yu, Tao and Jin, Haopeng and Wang, Hao and Chai, Shenghua and Yang, Yujia and Gong, Junhao and Guo, Jiaming and Zhang, Minghui and Chen, Xinlong and Zhang, Zhenghao and Zhou, Yuxuan and Xiong, Yufei and Zhang, Shanbin and Yang, Jiabing and Zhang, YiFan and Yi, Hongzhu and Wang, Xinming and Zhong, Cheng and Ma, Xiao and Zhang, Zhang and Huang, Yan and Wang, Liang},
  eprint = {2601.23232},
  primaryclass = {cs.CV},
  title = {ShotFinder: Imagination-Driven Open-Domain Video Shot Retrieval via Web Search},
  url = {https://arxiv.org/abs/2601.23232},
  year = {2026},
}
""",
        prompt={
            "query": "Find the video keyframe that matches the given description of its content and look."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        ds = load_dataset(
            self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            split="train",
        )
        queries, relevant_docs = [], {}
        for row in ds.select_columns(
            ["id", "Description", "Clip Description", *_FACTORS.values()]
        ):
            factor = _FACTORS.get(row["Description"])
            if factor is None:
                continue
            text = f"{row['Clip Description'].strip()} {row[factor].strip()}"
            queries.append({"id": f"q_{row['id']}", "text": text})
            relevant_docs[f"q_{row['id']}"] = {row["id"]: 1}
        corpus = ds.select_columns(["id", "image"])
        for split in self.metadata.eval_splits:
            self.dataset["default"][split] = RetrievalSplitData(
                queries=Dataset.from_list(queries),
                corpus=corpus,
                relevant_docs=relevant_docs,
                top_ranked=None,
            )
        self.data_loaded = True
