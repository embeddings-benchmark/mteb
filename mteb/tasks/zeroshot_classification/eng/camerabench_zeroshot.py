"""Zero-shot (label-text matching) variants of the CameraBench probes.

Same clips, same source-grouped test split and same label sets as the `CameraBench*Probe` tasks, but there is no
support set: each tag is described by a few natural-language phrasings, and the model is scored on whether the
phrasing it ranks first (video as the query, phrasings as the corpus) belongs to the clip's tag.

Prompt handling: every tag has `len(templates)` phrasings and each phrasing is its own corpus document; a query is
correct if the top-ranked document is any phrasing of its tag (max over phrasings). Every tag has the same number
of phrasings, so chance stays 1 / number of tags. Phrasings were fixed before any model was run and are not tuned.
Main score: balanced accuracy (macro recall over tags), as for the probes, because the test split is imbalanced.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from datasets import Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.tasks.classification.eng._camerabench import (
    BIBTEX,
    REPO,
    REVISION,
    ROTATION,
    SPEED,
    STEADINESS,
    TRANSLATION,
    probe_splits,
)

if TYPE_CHECKING:
    from mteb.types import RelevantDocumentsType

PHRASINGS: dict[str, list[str]] = {
    # steadiness
    "no-shaking": [
        "A video shot with a perfectly steady camera, with no shaking.",
        "The camera is completely stable and does not shake.",
        "A stable, tripod-like shot with no camera shake.",
    ],
    "minimal-shaking": [
        "A video shot with a mostly steady camera and only minimal shaking.",
        "The camera shakes very slightly.",
        "A shot with a small amount of handheld camera shake.",
    ],
    "unsteady": [
        "A video shot with an unsteady, shaky camera.",
        "The camera shakes noticeably throughout the shot.",
        "A handheld shot with clearly visible camera shake.",
    ],
    "very-unsteady": [
        "A video shot with a very unsteady camera that shakes violently.",
        "The camera shakes heavily and the footage is very jittery.",
        "An extremely shaky shot with strong camera shake.",
    ],
    # speed
    "regular-speed": [
        "The camera moves at a regular, moderate speed.",
        "A shot in which the camera moves at a normal pace.",
        "The camera movement has an ordinary speed.",
    ],
    "slow-speed": [
        "The camera moves slowly.",
        "A shot with a slow camera movement.",
        "The camera drifts at a slow pace.",
    ],
    "fast-speed": [
        "The camera moves fast.",
        "A shot with a rapid camera movement.",
        "The camera moves quickly at a high speed.",
    ],
    # rotation
    "pan-left": [
        "The camera pans to the left.",
        "A shot in which the camera rotates left horizontally (pan left).",
        "The camera turns leftward on its vertical axis.",
    ],
    "pan-right": [
        "The camera pans to the right.",
        "A shot in which the camera rotates right horizontally (pan right).",
        "The camera turns rightward on its vertical axis.",
    ],
    "tilt-up": [
        "The camera tilts up.",
        "A shot in which the camera rotates upward (tilt up).",
        "The camera pitches upward vertically.",
    ],
    "tilt-down": [
        "The camera tilts down.",
        "A shot in which the camera rotates downward (tilt down).",
        "The camera pitches downward vertically.",
    ],
    "roll-CW": [
        "The camera rolls clockwise.",
        "A shot in which the camera rotates clockwise around its viewing axis (roll clockwise).",
        "The image rotates clockwise as the camera rolls.",
    ],
    "roll-CCW": [
        "The camera rolls counterclockwise.",
        "A shot in which the camera rotates counterclockwise around its viewing axis (roll counterclockwise).",
        "The image rotates counterclockwise as the camera rolls.",
    ],
    # translation
    "dolly-in": [
        "The camera dollies in, moving forward.",
        "A shot in which the camera physically moves forward toward the scene (dolly in).",
        "The camera moves closer to the subject.",
    ],
    "dolly-out": [
        "The camera dollies out, moving backward.",
        "A shot in which the camera physically moves backward away from the scene (dolly out).",
        "The camera moves away from the subject.",
    ],
    "truck-left": [
        "The camera trucks to the left.",
        "A shot in which the camera physically moves sideways to the left (truck left).",
        "The camera slides leftward.",
    ],
    "truck-right": [
        "The camera trucks to the right.",
        "A shot in which the camera physically moves sideways to the right (truck right).",
        "The camera slides rightward.",
    ],
    "pedestal-up": [
        "The camera pedestals up, rising vertically.",
        "A shot in which the camera physically moves upward (pedestal up).",
        "The camera rises straight up.",
    ],
    "pedestal-down": [
        "The camera pedestals down, lowering vertically.",
        "A shot in which the camera physically moves downward (pedestal down).",
        "The camera descends straight down.",
    ],
}

_STATS_NOTE = (
    "Zero-shot variant of the matching probe: no support set; the model ranks three natural-language phrasings per tag "
    "against the clip and the top-ranked phrasing decides the predicted tag (max over phrasings). Same clips and "
    "source-grouped test split as the probe. The main score is balanced accuracy (macro recall over tags); the plain "
    "accuracy is reported too. Chance is 1 / number of tags."
)


class _CameraBenchZeroShotBase(AbsTaskRetrieval):
    """Retrieval-format zero-shot classification on a family of CameraBench tags."""

    query_prompt_type = None
    document_prompt_type = None
    tags: list[str]

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        raw = load_dataset(REPO, revision=REVISION, split="test")
        test = probe_splits(raw, self.tags, multilabel=False)["test"]
        corpus_rows, class_of_doc = [], {}
        for ci, tag in enumerate(self.tags):
            for ti, text in enumerate(PHRASINGS[tag]):
                doc_id = f"c{ci}_t{ti}"
                corpus_rows.append({"id": doc_id, "text": text})
                class_of_doc[doc_id] = ci
        labels = test["label"]
        queries = test.select_columns(["video"]).add_column(
            "id", [f"q{i}" for i in range(len(test))]
        )
        relevant_docs = {
            f"q{i}": {d: 1 for d, c in class_of_doc.items() if c == label}
            for i, label in enumerate(labels)
        }
        self._gold = {f"q{i}": label for i, label in enumerate(labels)}
        self.dataset = {
            "default": {
                "test": RetrievalSplitData(
                    queries=queries,
                    corpus=Dataset.from_list(corpus_rows),
                    relevant_docs=relevant_docs,
                    top_ranked=None,
                )
            }
        }
        self.data_loaded = True

    def task_specific_scores(
        self,
        scores: dict[str, dict[str, float]],
        qrels: RelevantDocumentsType,
        results: dict[str, dict[str, float]],
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, float]:
        # A query is correct iff the top-ranked phrasing belongs to the gold tag. Every tag has several relevant
        # phrasings, so recall_1 is 1 / len(phrasings) at best, never 1: test for > 0, not == 1.
        per_class: dict[int, list[float]] = defaultdict(list)
        for qid, s in scores.items():
            per_class[self._gold[qid]].append(float(s["recall_1"] > 0))
        macro = sum(sum(v) / len(v) for v in per_class.values()) / len(per_class)
        n = sum(len(v) for v in per_class.values())
        acc = sum(sum(v) for v in per_class.values()) / n
        return {"balanced_accuracy": macro, "accuracy": acc}


def _meta(name: str, family: str, what: str, probe: str) -> TaskMetadata:
    return TaskMetadata(
        name=name,
        description=f"Zero-shot version of {probe}: {what} from the public CameraBench release. {_STATS_NOTE}",
        reference="https://arxiv.org/abs/2504.15376",
        dataset={"path": REPO, "revision": REVISION},
        type="VideoZeroshotClassification",
        category="v2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="balanced_accuracy",
        date=("2025-04-21", "2025-04-21"),
        domains=["Web", "Entertainment"],
        task_subtypes=["Activity recognition"],
        license="cc-by-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["video", "text"],
        sample_creation="found",
        bibtex_citation=BIBTEX,
        is_beta=True,
    )


class CameraBenchSteadinessZeroShot(_CameraBenchZeroShotBase):
    tags = STEADINESS
    metadata = _meta(
        "CameraBenchSteadinessZeroShot",
        "steadiness",
        "how steady the camera is (no-shaking, minimal-shaking, unsteady, very-unsteady)",
        "CameraBenchSteadinessProbe",
    )


class CameraBenchSpeedZeroShot(_CameraBenchZeroShotBase):
    tags = SPEED
    metadata = _meta(
        "CameraBenchSpeedZeroShot",
        "speed",
        "how fast the camera moves (regular, slow, fast)",
        "CameraBenchSpeedProbe",
    )


class CameraBenchRotationZeroShot(_CameraBenchZeroShotBase):
    tags = ROTATION
    metadata = _meta(
        "CameraBenchRotationZeroShot",
        "rotation",
        "which rotation the camera performs (pan left/right, tilt up/down, roll CW/CCW); clips with exactly one rotation tag",
        "CameraBenchRotationSingleTagProbe",
    )


class CameraBenchTranslationZeroShot(_CameraBenchZeroShotBase):
    tags = TRANSLATION
    metadata = _meta(
        "CameraBenchTranslationZeroShot",
        "translation",
        "which translation the camera performs (dolly in/out, truck left/right, pedestal up/down); clips with exactly one translation tag",
        "CameraBenchTranslationSingleTagProbe",
    )
