from __future__ import annotations

import random
import re
from typing import Any

from datasets import Dataset, Video, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_REVISION = "659f73c8899d81ffebd85876e3cdd137435b5e1b"
# One swapped copy per clip, so every query is a two-way choice and chance is exactly 0.5
# (with 2-4 candidates chance was 0.39 and moved with the candidate count).
_MAX_NEGATIVES = 1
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
            "is a CameraBench clip and the candidates are its expert caption plus one copy "
            "of it in which a single camera term is swapped for its opposite (left/right, up/down, "
            "forward/backward, clockwise/counterclockwise, zoom in/out). The video is the same for "
            "all candidates and the wording differs by one term, so a model has to read the motion "
            "rather than the scene. Clips whose caption has no swappable term are dropped (874 of "
            "1,071 remain). Each query is a two-way choice (the expert caption and one swapped copy), "
            "so chance is exactly 0.5; the gold caption is the second candidate in half of the queries, "
            "so tied scores also give 0.5. The swaps are generated at load time with a fixed seed."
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
            rows = []
            for row in ds:
                negatives = _swap_candidates(row["caption"])
                if not negatives:
                    continue
                random.Random(row["path"]).shuffle(negatives)
                rows.append((row, negatives[:_MAX_NEGATIVES]))
            # Candidate ids are positional (`_c0`, `_c1`) and the evaluator breaks score ties by doc id
            # descending, so a tied query goes to the last candidate. Put the gold caption last in exactly
            # half of the queries, so a model that cannot tell the candidates apart (all scores equal,
            # e.g. a truncated text window) scores 0.5 instead of whatever the positions happen to give.
            gold_last = [True] * (len(rows) - len(rows) // 2) + [False] * (
                len(rows) // 2
            )
            random.Random(0).shuffle(gold_last)
            for (row, negatives), last in zip(rows, gold_last, strict=True):
                candidates = (
                    [*negatives, row["caption"]]
                    if last
                    else [row["caption"], *negatives]
                )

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
