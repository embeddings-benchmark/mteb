from __future__ import annotations

from typing import Any

from datasets import Video, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_REVISION = "659f73c8899d81ffebd85876e3cdd137435b5e1b"


class CameraBenchT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CameraBenchT2VRetrieval",
        description=(
            "Retrieve the video clip that matches an expert-written caption of its camera movement "
            "(for example 'The camera slowly dollies forward while tilting up') from the public "
            "CameraBench release (1,071 GIF clips, decoded from the upstream repository). The corpus is the whole test set, so the clips differ "
            "in content as well as in camera motion."
        ),
        reference="https://arxiv.org/abs/2504.15376",
        dataset={
            "path": "syCen/CameraBench",
            "revision": _REVISION,
        },
        type="Any2AnyRetrieval",
        category="t2v",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["text", "video"],
        date=("2025-04-21", "2025-04-21"),
        domains=["Web", "Entertainment"],
        task_subtypes=["Caption Pairing"],
        license="cc-by-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{lin_understanding_2025,
  archiveprefix = {arXiv},
  author = {Lin, Zhiqiu and Cen, Siyuan and Jiang, Daniel and Karhade, Jay and Wang, Hewei and Mitra, Chancharik and Ling, Tiffany and Huang, Yuhan and Liu, Sifan and Chen, Mingyu and Zawar, Rushikesh and Bai, Xue and Du, Yilun and Gan, Chuang and Ramanan, Deva},
  eprint = {2504.15376},
  primaryclass = {cs.CV},
  title = {Towards Understanding Camera Motions in Any Video},
  url = {https://arxiv.org/abs/2504.15376},
  year = {2025},
}
""",
        prompt={
            "query": "Find the video clip whose camera movement matches the given caption."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        for split in self.metadata.eval_splits:
            dataset = load_dataset(
                self.metadata.dataset["path"],
                revision=self.metadata.dataset["revision"],
                split=split,
            )
            ids = [str(i) for i in range(len(dataset))]
            dataset = dataset.add_column("id", ids)
            queries = dataset.select_columns(["id", "caption"]).rename_column(
                "caption", "text"
            )
            # pin the GIFs to the dataset revision instead of the moving `main`
            corpus = (
                dataset.select_columns(["id", "Video"])
                .map(
                    lambda row: {
                        "video": row["Video"].replace(
                            "/resolve/main/", f"/resolve/{_REVISION}/"
                        )
                    },
                    remove_columns=["Video"],
                )
                .cast_column("video", Video())
            )
            self.dataset["default"][split] = RetrievalSplitData(
                queries=queries,
                corpus=corpus,
                relevant_docs={i: {i: 1} for i in ids},
                top_ranked=None,
            )
        self.data_loaded = True
