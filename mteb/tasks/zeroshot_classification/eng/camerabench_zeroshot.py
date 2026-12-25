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

from typing import TYPE_CHECKING, Any

import numpy as np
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

# Set B: terse label style (no full sentence), the form a tag list or a "camera: <tag>" caption would take.
# Set C: plain language without cinematography terms (no "pan", "tilt", "dolly", "truck", "pedestal", "roll" in the text),
# which separates "does not understand the camera" from "does not know the term".
# Sets B and C were written after set A's two-model pilot was seen, before any other model was run, and are not tuned.
PHRASINGS_B: dict[str, list[str]] = {
    "no-shaking": ["camera: no shaking", "steady camera", "locked-off shot"],
    "minimal-shaking": [
        "camera: minimal shaking",
        "slight camera shake",
        "nearly steady camera",
    ],
    "unsteady": ["camera: unsteady", "shaky camera", "noticeable camera shake"],
    "very-unsteady": [
        "camera: very unsteady",
        "extremely shaky camera",
        "violent camera shake",
    ],
    "regular-speed": [
        "camera speed: regular",
        "moderate camera speed",
        "normal-speed camera movement",
    ],
    "slow-speed": [
        "camera speed: slow",
        "slow camera movement",
        "slowly moving camera",
    ],
    "fast-speed": [
        "camera speed: fast",
        "fast camera movement",
        "quickly moving camera",
    ],
    "pan-left": ["camera pan left", "pan left", "leftward pan"],
    "pan-right": ["camera pan right", "pan right", "rightward pan"],
    "tilt-up": ["camera tilt up", "tilt up", "upward tilt"],
    "tilt-down": ["camera tilt down", "tilt down", "downward tilt"],
    "roll-CW": ["camera roll clockwise", "roll clockwise", "clockwise roll"],
    "roll-CCW": [
        "camera roll counterclockwise",
        "roll counterclockwise",
        "counterclockwise roll",
    ],
    "dolly-in": ["camera dolly in", "dolly in", "forward dolly"],
    "dolly-out": ["camera dolly out", "dolly out", "backward dolly"],
    "truck-left": ["camera truck left", "truck left", "leftward truck"],
    "truck-right": ["camera truck right", "truck right", "rightward truck"],
    "pedestal-up": ["camera pedestal up", "pedestal up", "upward pedestal"],
    "pedestal-down": ["camera pedestal down", "pedestal down", "downward pedestal"],
}

PHRASINGS_C: dict[str, list[str]] = {
    "no-shaking": [
        "The footage is perfectly still with no jitter.",
        "The camera does not wobble at all.",
        "Smooth footage without any wobble.",
    ],
    "minimal-shaking": [
        "The footage wobbles only a tiny bit.",
        "The camera has a slight tremble.",
        "Almost smooth footage with a faint tremble.",
    ],
    "unsteady": [
        "The footage visibly wobbles.",
        "The camera jitters in a noticeable way.",
        "Footage with obvious wobble.",
    ],
    "very-unsteady": [
        "The footage jolts and jerks constantly.",
        "The camera is thrown around so the image is extremely jittery.",
        "Footage with violent jolting.",
    ],
    "regular-speed": [
        "The camera travels at an everyday pace.",
        "The camera moves at a steady, average pace.",
        "The camera progresses at a middling pace.",
    ],
    "slow-speed": [
        "The camera creeps along slowly.",
        "The camera movement is leisurely.",
        "The camera glides gently at a low pace.",
    ],
    "fast-speed": [
        "The camera zips along quickly.",
        "The camera movement is brisk and rapid.",
        "The camera rushes along at a high pace.",
    ],
    "pan-left": [
        "The camera swings to the left from a fixed spot.",
        "The view turns toward the left while the camera stays in place.",
        "The camera sweeps leftward without changing position.",
    ],
    "pan-right": [
        "The camera swings to the right from a fixed spot.",
        "The view turns toward the right while the camera stays in place.",
        "The camera sweeps rightward without changing position.",
    ],
    "tilt-up": [
        "The camera tips upward from a fixed spot.",
        "The view turns upward while the camera stays in place.",
        "The camera angles up to look higher without changing position.",
    ],
    "tilt-down": [
        "The camera tips downward from a fixed spot.",
        "The view turns downward while the camera stays in place.",
        "The camera angles down to look lower without changing position.",
    ],
    "roll-CW": [
        "The camera twists clockwise around the direction it is pointing.",
        "The camera rotates clockwise about its own lens axis.",
        "The camera turns clockwise like a dial while still pointing at the same spot.",
    ],
    "roll-CCW": [
        "The camera twists counterclockwise around the direction it is pointing.",
        "The camera rotates counterclockwise about its own lens axis.",
        "The camera turns counterclockwise like a dial while still pointing at the same spot.",
    ],
    "dolly-in": [
        "The camera travels forward toward what it is filming.",
        "The camera advances closer to the scene.",
        "The camera is carried forward and gets closer.",
    ],
    "dolly-out": [
        "The camera travels backward away from what it is filming.",
        "The camera retreats further from the scene.",
        "The camera is carried backward and gets farther away.",
    ],
    "truck-left": [
        "The camera slides sideways to the left while pointing straight ahead.",
        "The camera travels leftward without turning.",
        "The camera moves left and keeps its direction.",
    ],
    "truck-right": [
        "The camera slides sideways to the right while pointing straight ahead.",
        "The camera travels rightward without turning.",
        "The camera moves right and keeps its direction.",
    ],
    "pedestal-up": [
        "The camera is lifted straight up without tilting.",
        "The camera rises vertically while pointing straight ahead.",
        "The camera moves upward and keeps its direction.",
    ],
    "pedestal-down": [
        "The camera is lowered straight down without tilting.",
        "The camera sinks vertically while pointing straight ahead.",
        "The camera moves downward and keeps its direction.",
    ],
}

# Set A is the registered main score; B and C are wording controls scored from the same encode (see task_specific_scores).
PHRASING_SETS: dict[str, dict[str, list[str]]] = {
    "A": PHRASINGS,
    "B": PHRASINGS_B,
    "C": PHRASINGS_C,
}


_STATS_NOTE = (
    "Zero-shot variant of the matching probe: no support set; the model ranks three natural-language phrasings per tag "
    "against the clip and the top-ranked phrasing decides the predicted tag (max over phrasings). Same clips and "
    "source-grouped test split as the probe. The main score is balanced accuracy (macro recall over tags) with phrasing "
    "set A; the plain accuracy is reported too. Two further phrasing sets (B: terse labels, C: plain language without "
    "cinematography terms) and calibration, shuffle and bias controls are reported as extra scores from the same encode. "
    "Chance is 1 / number of tags."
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
        for set_name, phrasings in PHRASING_SETS.items():
            for ci, tag in enumerate(self.tags):
                for ti, text in enumerate(phrasings[tag]):
                    doc_id = f"{set_name}_c{ci}_t{ti}"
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
        """Score every phrasing set from the one retrieval result (the corpus holds all sets, so clips are encoded once).

        `balanced_accuracy` and `accuracy` are the registered main scores: set A, max over its phrasings (the tag of the
        best-matching phrasing is the prediction), macro recall over the tags present in the test split. The retrieval
        metrics of the base class (ndcg, recall, ...) rank all sets together and are not meaningful here.
        Controls, all from the same similarities, no re-encoding:
          balanced_accuracy_set{A,B,C}   wording sets; _setmean / _setmin / _setmax summarise them
          balanced_accuracy_meanagg_set* mean instead of max over a tag's phrasings
          balanced_accuracy_calibrated_set*  per-tag mean over the test clips subtracted first (transductive, unlabeled)
          balanced_accuracy_shuffled_setA    gold labels permuted (20 fixed seeds, mean): should sit at 1 / number of tags
          pred_share_set*_<tag>              share of clips predicted as each tag (bias check)
          opposite_error_share_set*          rotation/translation only: among wrong predictions, share that are the tag's
                                             opposite (pan left <-> pan right ...); 1 / (K - 1) if errors were uniform
        """
        qids = sorted(self._gold, key=lambda q: int(q[1:]))
        gold = np.array([self._gold[q] for q in qids])
        n_tags = len(self.tags)

        def balanced(pred: np.ndarray, y: np.ndarray) -> float:
            return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))

        out: dict[str, float] = {}
        set_scores: list[float] = []
        for set_name, phrasings in PHRASING_SETS.items():
            n_phr = len(phrasings[self.tags[0]])
            # sims[q, tag, phrasing]; a missing document raises KeyError (top_k must cover the whole corpus)
            sims = np.array(
                [
                    [
                        [results[q][f"{set_name}_c{c}_t{t}"] for t in range(n_phr)]
                        for c in range(n_tags)
                    ]
                    for q in qids
                ]
            )
            tag_max = sims.max(axis=2)
            pred = tag_max.argmax(axis=1)
            bal = balanced(pred, gold)
            set_scores.append(bal)
            out[f"balanced_accuracy_set{set_name}"] = bal
            out[f"balanced_accuracy_meanagg_set{set_name}"] = balanced(
                sims.mean(axis=2).argmax(axis=1), gold
            )
            out[f"balanced_accuracy_calibrated_set{set_name}"] = balanced(
                (tag_max - tag_max.mean(axis=0, keepdims=True)).argmax(axis=1), gold
            )
            for c, tag in enumerate(self.tags):
                out[f"pred_share_set{set_name}_{tag}"] = float(np.mean(pred == c))
            if (
                n_tags == 6
            ):  # rotation and translation: tags come in opposite pairs (0,1), (2,3), (4,5)
                wrong = pred != gold
                out[f"opposite_error_share_set{set_name}"] = (
                    float(np.mean(pred[wrong] == (gold[wrong] ^ 1)))
                    if wrong.any()
                    else 0.0
                )
            if set_name == "A":
                out["balanced_accuracy"] = bal
                out["accuracy"] = float(np.mean(pred == gold))
                out["balanced_accuracy_shuffled_setA"] = float(
                    np.mean(
                        [
                            balanced(
                                pred, np.random.default_rng(seed).permutation(gold)
                            )
                            for seed in range(20)
                        ]
                    )
                )
        out["balanced_accuracy_setmean"] = float(np.mean(set_scores))
        out["balanced_accuracy_setmin"] = float(np.min(set_scores))
        out["balanced_accuracy_setmax"] = float(np.max(set_scores))
        return out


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
