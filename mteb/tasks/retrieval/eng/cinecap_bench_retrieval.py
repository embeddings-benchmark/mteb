from __future__ import annotations

import json
import pathlib
from typing import Any

from datasets import Dataset, Video
from huggingface_hub import hf_hub_download

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_REPO = "hector-mao/CineCap-Bench"
_REVISION = "ef76ed59ce190bd4e8c095f68dc9d430b4656453"
_ANNOTATIONS = "CineCap_full_test_benchmark_total_472.json"


class CineCapBenchRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CineCapBenchRetrieval",
        description=(
            "Retrieve the single-shot film clip that matches a manually written cinematographic "
            "caption from CineCap-Bench (472 clips). Each caption describes how the clip is filmed: "
            "camera movement, shot size, depth of field, composition and shooting angle, together "
            "with what the subject does. Clips are read from the upstream repository at the original "
            "resolution (up to 4K)."
        ),
        reference="https://arxiv.org/abs/2606.24636",
        dataset={
            "path": _REPO,
            "revision": _REVISION,
        },
        type="Any2AnyRetrieval",
        category="t2v",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["text", "video"],
        date=("2026-06-23", "2026-06-23"),
        domains=["Entertainment", "Web"],
        task_subtypes=["Caption Pairing"],
        license="not specified",  # upstream dataset card states no licence
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{mao_cinecap_2026,
  archiveprefix = {arXiv},
  author = {Mao, Xinyu and Zeng, Yuhui and Liu, Xiaokun and Qin, Wenyu and Wang, Meng and Tao, Xin and Wan, Pengfei and Xing, Xiaohan and Meng, Max},
  eprint = {2606.24636},
  primaryclass = {cs.CV},
  title = {CineCap: Structured Reasoning with Spatio-Temporal Anchors for Cinematographic Video Captioning},
  url = {https://arxiv.org/abs/2606.24636},
  year = {2026},
}
""",
        prompt={
            "query": "Find the film clip that matches the given cinematographic caption."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        # The repo mixes a JSON file and a video folder, which `load_dataset` cannot read as one dataset.
        annotations = hf_hub_download(
            self.metadata.dataset["path"],
            _ANNOTATIONS,
            repo_type="dataset",
            revision=self.metadata.dataset["revision"],
        )
        with pathlib.Path(annotations).open(encoding="utf-8") as f:
            records = json.load(f)
        base = f"https://huggingface.co/datasets/{_REPO}/resolve/{_REVISION}/"
        ids = [str(i) for i in range(len(records))]
        queries = Dataset.from_dict(
            {"id": ids, "text": [r["gt_caption"].strip() for r in records]}
        )
        corpus = Dataset.from_dict(
            {"id": ids, "video": [base + r["video_path"] for r in records]}
        ).cast_column("video", Video())
        for split in self.metadata.eval_splits:
            self.dataset["default"][split] = RetrievalSplitData(
                queries=queries,
                corpus=corpus,
                relevant_docs={i: {i: 1} for i in ids},
                top_ranked=None,
            )
        self.data_loaded = True
