from __future__ import annotations

import random
import re
from typing import Any

from datasets import Dataset, Video, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_REVISION = "659f73c8899d81ffebd85876e3cdd137435b5e1b"
_MAX_NEGATIVES = 3
_QUESTION = "Which caption correctly describes the camera movement in this video?"

# Opposite camera terms; "in"/"out" only count right after a "zoom" word.
_PAIRS = [
    ("left", "right"),
    ("leftward", "rightward"),
    ("up", "down"),
    ("upward", "downward"),
    ("forward", "backward"),
    ("clockwise", "counterclockwise"),
    ("ascends", "descends"),
    ("ascending", "descending"),
    ("in", "out"),
]
_OPPOSITE = dict(_PAIRS) | {b: a for a, b in _PAIRS}
_WORD = re.compile(r"[A-Za-z]+")


def _swap_candidates(caption: str) -> list[str]:
    """Captions that differ from `caption` by exactly one swapped camera term."""
    words = list(_WORD.finditer(caption))
    out: list[str] = []
    for i, match in enumerate(words):
        word = match.group().lower()
        if word not in _OPPOSITE:
            continue
        if word in {"in", "out"} and not (
            i > 0 and words[i - 1].group().lower().startswith("zoom")
        ):
            continue
        new = _OPPOSITE[word]
        new = new.capitalize() if match.group()[:1].isupper() else new
        out.append(caption[: match.start()] + new + caption[match.end() :])
    return list(dict.fromkeys(out))


class CameraBenchCaptionSwapVideoCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CameraBenchCaptionSwap",
        description=(
            "Pick the caption that correctly describes the camera movement of a video. Each query "
            "is a CameraBench clip and the candidates are its expert caption plus up to three copies "
            "of it in which a single camera term is swapped for its opposite (left/right, up/down, "
            "forward/backward, clockwise/counterclockwise, zoom in/out). The video is the same for "
            "all candidates and the wording differs by one term, so a model has to read the motion "
            "rather than the scene. Clips whose caption has no swappable term are dropped (874 of "
            "1,071 remain). The swaps are generated at load time with a fixed seed."
        ),
        reference="https://arxiv.org/abs/2504.15376",
        dataset={
            "path": "syCen/CameraBench",
            "revision": _REVISION,
        },
        type="VideoCentricQA",
        category="vt2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-04-21", "2025-04-21"),
        domains=["Web", "Entertainment"],
        task_subtypes=["Question answering"],
        license="cc-by-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["video", "text"],
        sample_creation="created",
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
            query_rows: list[dict] = []
            corpus_rows: list[dict] = []
            relevant_docs: dict[str, dict[str, int]] = {}
            top_ranked: dict[str, list[str]] = {}
            for row in ds:
                negatives = _swap_candidates(row["caption"])
                if not negatives:
                    continue
                clip_id = row["path"]
                rng = random.Random(clip_id)
                rng.shuffle(negatives)
                candidates = [row["caption"], *negatives[:_MAX_NEGATIVES]]
                rng.shuffle(candidates)

                qid = f"q{len(query_rows)}"
                query_rows.append(
                    {
                        "id": qid,
                        "text": _QUESTION,
                        # pin the GIF to the dataset revision instead of the moving `main`
                        "video": row["Video"].replace(
                            "/resolve/main/", f"/resolve/{_REVISION}/"
                        ),
                    }
                )
                top_ranked[qid] = []
                for j, candidate in enumerate(candidates):
                    doc_id = f"{qid}_c{j}"
                    corpus_rows.append({"id": doc_id, "text": candidate})
                    top_ranked[qid].append(doc_id)
                    if candidate == row["caption"]:
                        relevant_docs[qid] = {doc_id: 1}

            self.dataset["default"][split] = RetrievalSplitData(
                queries=Dataset.from_list(query_rows).cast_column("video", Video()),
                corpus=Dataset.from_list(corpus_rows),
                relevant_docs=relevant_docs,
                top_ranked=top_ranked,
            )
        self.data_loaded = True
