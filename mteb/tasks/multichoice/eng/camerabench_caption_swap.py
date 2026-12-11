from __future__ import annotations

import random
import re
from typing import TYPE_CHECKING, Any

from datasets import Dataset, Video, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

if TYPE_CHECKING:
    from mteb.types import RelevantDocumentsType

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

# Each swappable word as (axis, sign). Opposite words share an axis and have opposite signs, so a model that
# always prefers one direction ("forward", "up", ...) can be neutralised per axis (see `balanced_accuracy`).
_DIRECTION = {
    **dict.fromkeys(("right", "rightward"), ("x", 1)),
    **dict.fromkeys(("left", "leftward"), ("x", -1)),
    **dict.fromkeys(("up", "upward", "ascends", "ascending"), ("y", 1)),
    **dict.fromkeys(("down", "downward", "descends", "descending"), ("y", -1)),
    "forward": ("z", 1),
    "backward": ("z", -1),
    "clockwise": ("roll", 1),
    "counterclockwise": ("roll", -1),
    "in": ("zoom", 1),
    "out": ("zoom", -1),
}

# A swap only counts when the clause holding the word is about the camera. Words that describe the subject
# ("as the person turns left", "they jump up"), a position ("on the rear right") or the gaze ("looks down at")
# are not camera movements and are skipped.
_CLAUSE_BOUNDARY = re.compile(
    r"[.;,]| as | while | then | before | after | which | where | when "
)
_CAMERA_CLAUSE = re.compile(
    r"\b(camera|drone|shot|footage|view|viewpoint|frame|perspective|it|its|motion|movement|direction|angle"
    r"|path|trajectory|rotation|transition|shift)\b"
    r"|\b(mov|dolly|dollies|dollying|truck|pan|tilt|roll|arc|angl|zoom|track|pedestal|crane|fly|flies|flying"
    r"|orbit|push|pull|rotat|spiral|drift|glid|slid|sweep|spin|swing|ascend|descend|rise|rising|lift|lower"
    r"|shift)\w*",
    re.IGNORECASE,
)


def _clause(caption: str, match: re.Match) -> str:
    start = 0
    for boundary in _CLAUSE_BOUNDARY.finditer(caption[: match.start()]):
        start = boundary.end()
    following = _CLAUSE_BOUNDARY.search(caption, match.end())
    return caption[start : following.start() if following else len(caption)]


def _swaps(caption: str) -> list[tuple[str, str]]:
    """(swapped caption, original word) for every camera term that can be swapped for its opposite."""
    words = list(_WORD.finditer(caption))
    out: dict[str, str] = {}
    for i, match in enumerate(words):
        word = match.group().lower()
        if word not in _OPPOSITE:
            continue
        if word in {"in", "out"} and not (
            i > 0 and words[i - 1].group().lower().startswith("zoom")
        ):
            continue
        if not _CAMERA_CLAUSE.search(_clause(caption, match)):
            continue
        new = _OPPOSITE[word]
        new = new.capitalize() if match.group()[:1].isupper() else new
        out.setdefault(caption[: match.start()] + new + caption[match.end() :], word)
    return list(out.items())


def _swap_candidates(caption: str) -> list[str]:
    """Captions that differ from `caption` by exactly one swapped camera term."""
    return [swapped for swapped, _ in _swaps(caption)]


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
            "so tied scores also give 0.5. Only swaps of camera terms are used (words about the subject "
            "or a position are skipped). The gold caption names one direction of each axis more often "
            "than the other (e.g. forward over backward), so the main score weights the queries so that "
            "both directions of every axis count equally; a model that always prefers one direction then "
            "scores 0.5. The plain accuracy is reported too. The swaps are generated at load time with a "
            "fixed seed."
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
        main_score="direction_balanced_accuracy",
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
                swaps = _swaps(row["caption"])
                if not swaps:
                    continue
                random.Random(row["path"]).shuffle(swaps)
                swaps = swaps[:_MAX_NEGATIVES]
                rows.append((row, [s for s, _ in swaps], _DIRECTION[swaps[0][1]]))
            # Candidate ids are positional (`_c0`, `_c1`) and the evaluator breaks score ties by doc id
            # descending, so a tied query goes to the last candidate. Put the gold caption last in exactly
            # half of the queries, so a model that cannot tell the candidates apart (all scores equal,
            # e.g. a truncated text window) scores 0.5 instead of whatever the positions happen to give.
            gold_last = [True] * (len(rows) - len(rows) // 2) + [False] * (
                len(rows) // 2
            )
            random.Random(0).shuffle(gold_last)
            gold_direction: dict[str, tuple[str, int]] = {}
            for (row, negatives, direction), last in zip(rows, gold_last, strict=True):
                candidates = (
                    [*negatives, row["caption"]]
                    if last
                    else [row["caption"], *negatives]
                )

                qid = f"q{len(query_rows)}"
                gold_direction[qid] = direction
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

            self._gold_direction = gold_direction
            self.dataset["default"][split] = RetrievalSplitData(
                queries=Dataset.from_list(query_rows).cast_column("video", Video()),
                corpus=Dataset.from_list(corpus_rows),
                relevant_docs=relevant_docs,
                top_ranked=top_ranked,
            )
        self.data_loaded = True

    def balanced_accuracy(self, correct: dict[str, bool]) -> float:
        """Accuracy with the two directions of every axis weighted equally.

        Per axis (left/right, up/down, forward/backward, clockwise/counterclockwise, zoom in/out) the accuracy
        on queries whose gold caption names the positive direction and on those naming the negative direction
        are averaged; the axes are weighted by their share of the queries. A model that always picks one
        direction scores exactly 0.5.
        """
        by_axis: dict[str, dict[int, list[bool]]] = {}
        for qid, ok in correct.items():
            axis, sign = self._gold_direction[qid]
            by_axis.setdefault(axis, {}).setdefault(sign, []).append(ok)
        total = len(correct)
        score = 0.0
        for signs in by_axis.values():
            n_axis = sum(len(v) for v in signs.values())
            per_sign = [sum(v) / len(v) for v in signs.values()]
            score += n_axis / total * sum(per_sign) / len(per_sign)
        return score

    def task_specific_scores(
        self,
        scores: dict[str, dict[str, float]],
        qrels: RelevantDocumentsType,
        results: dict[str, dict[str, float]],
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, float]:
        correct = {qid: s["recall_1"] == 1 for qid, s in scores.items()}
        return {"direction_balanced_accuracy": self.balanced_accuracy(correct)}
