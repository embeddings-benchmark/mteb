from __future__ import annotations

from collections import defaultdict
from typing import Any

from datasets import Dataset, Video, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.tasks.classification.eng._camerabench import (
    BIBTEX,
    REVISION,
    pin_url,
    source_id,
)


class CameraBenchSameSourceRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CameraBenchSameSourceRetrieval",
        description=(
            "Retrieve the clip that matches a camera-movement caption among other clips cut from the "
            "same source video. CameraBench cuts one internet video into several clips with different "
            "camera movements, so the candidates of a query share their scene, subjects and style and "
            "differ mainly in the camera movement. Each query is ranked against the clips of its source "
            "video that carry a different set of expert tags, plus its own clip."
        ),
        reference="https://arxiv.org/abs/2504.15376",
        dataset={"path": "syCen/CameraBench", "revision": REVISION},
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
        sample_creation="created",
        bibtex_citation=BIBTEX,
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
            ds = load_dataset(
                self.metadata.dataset["path"],
                revision=self.metadata.dataset["revision"],
                split=split,
            )
            rows = [
                {
                    "id": str(i),
                    "source": source_id(row["path"]),
                    "tags": tuple(sorted(row["labels"])),
                    "caption": row["caption"].strip(),
                    "video": pin_url(row["Video"]),
                }
                for i, row in enumerate(ds)
            ]
            by_source: dict[str, list[dict]] = defaultdict(list)
            for row in rows:
                by_source[row["source"]].append(row)

            queries, relevant_docs, top_ranked = [], {}, {}
            for row in rows:
                negatives = [
                    other["id"]
                    for other in by_source[row["source"]]
                    if other["tags"] != row["tags"]
                ]
                if not negatives:
                    continue
                queries.append({"id": row["id"], "text": row["caption"]})
                relevant_docs[row["id"]] = {row["id"]: 1}
                top_ranked[row["id"]] = [row["id"], *negatives]

            used = {doc for docs in top_ranked.values() for doc in docs}
            corpus = Dataset.from_list(
                [{"id": r["id"], "video": r["video"]} for r in rows if r["id"] in used]
            ).cast_column("video", Video())
            self.dataset["default"][split] = RetrievalSplitData(
                queries=Dataset.from_list(queries),
                corpus=corpus,
                relevant_docs=relevant_docs,
                top_ranked=top_ranked,
            )
        self.data_loaded = True
