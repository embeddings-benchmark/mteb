"""Measure query instruction sensitivity on fixed retrieval galleries (MOEB #5363).

Run from the MTEB checkout with NumPy. Matplotlib is optional for --figure.

    git clone https://github.com/xueminchi/moeb-visual-prompts.git observations
    git -C observations checkout 7c5d41b857deedd4f4c6f86ba1b1b3cecca6e09d
    python scripts/analysis/moeb_prompt_sensitivity.py --observations observations \\
        --out results/prompts.json --figure results/prompts.pdf

This is an offline analysis of paired per-query measurements, without inference
or imports from the observation repository. Aggregate leaderboard scores alone
cannot recover cosine shifts or changes in top-ten membership.

D is the native wrapper default, P0 the empty instruction slot, P1 the task
sentence and P2–P4 rewrites. P2 changes one verb. Qwen's D and P1 coincide.
Scores are nDCG@10 in [0, 1] and rates are fractions. Intervals are pointwise
95% paired bootstrap intervals conditional on the gallery. Report each task
separately. Control interventions differ across models and cannot isolate
the effect of instruction training.

The text-query analysis resamples relevance groups (10,000 draws). For
COCOModalEquiv we resample matched sources (20,000 draws), holding the four
templates fixed for the mean difference from inserting "spoken".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

_GALLERIES = {
    "text": ("sci", "nf", "arg"),
    "image": ("flickr", "coco", "mars"),
    "audio": ("au", "clo", "mac"),
    "video": ("vatex", "msrvtt", "msvd"),
}


def _paired_intervals(deltas: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Resample entire relevance groups, retaining equal weight per query."""
    _, index, counts = np.unique(clusters, return_inverse=True, return_counts=True)
    groups = len(counts)
    totals = np.zeros((groups, deltas.shape[1]))
    np.add.at(totals, index, deltas)
    rng = np.random.default_rng(5363)
    estimates = np.empty((10_000, deltas.shape[1]))
    for start in range(0, len(estimates), 128):
        batch = estimates[start : start + 128]
        draw = rng.integers(groups, size=(len(batch), groups))
        batch[:] = totals[draw].sum(axis=1) / counts[draw].sum(axis=1)[:, None]
    return np.percentile(estimates, [2.5, 97.5], axis=0).T


def _check_vectors(n: int, *values: np.ndarray) -> None:
    if not n or any(v.shape != (n,) or not np.isfinite(v).all() for v in values):
        raise ValueError("Expected one finite value per query for each measurement")


def summarize_prompts(
    scores: dict[str, np.ndarray],
    shift: np.ndarray,
    lost: np.ndarray,
    first_changed: np.ndarray,
    clusters: np.ndarray,
    *,
    source_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize aligned queries. Shift compares P1 to P0, rank changes P2 to P1."""
    n = len(clusters)
    _check_vectors(n, *scores.values(), shift, lost, first_changed)
    if clusters.shape != (n,):
        raise ValueError("Expected one relevance group per query")
    if np.any((lost < 0) | (lost > 10)):
        raise ValueError("Top-ten replacement counts must be between 0 and 10")

    means = {key: float(values.mean(dtype=float)) for key, values in scores.items()}
    prompts = [means[f"P{i}"] for i in range(1, 5)]
    primary = scores["P1"].astype(float)
    deltas = np.column_stack([primary - scores[ref] for ref in ("P0", "D")])
    if source_weights is None:
        empty_ci, default_ci = _paired_intervals(deltas, clusters)
    else:
        empty_ci, default_ci = np.percentile(
            source_weights @ deltas, [2.5, 97.5], axis=0
        ).T
    return {
        "queries": n,
        "ndcg10": means,
        "p1_vs_empty_cosine_distance": float(shift.mean(dtype=float)),
        "p1_minus_empty": float(deltas[:, 0].mean()),
        "p1_minus_empty_ci95": empty_ci.tolist(),
        "p1_minus_default": float(deltas[:, 1].mean()),
        "p1_minus_default_ci95": default_ci.tolist(),
        "p1_to_p4_range": max(prompts) - min(prompts),
        "p2_minus_p1": means["P2"] - means["P1"],
        "p2_vs_p1_top1_changed": float(first_changed.mean()),
        "p2_vs_p1_top10_set_changed": float((lost > 0).mean()),
        "p2_vs_p1_top10_jaccard": float(((10 - lost) / (10 + lost)).mean()),
    }


def _controls(
    directory: Path,
    task: str,
    key: str,
    gallery: str,
    n: int,
    models: dict[str, str],
) -> list[dict[str, Any]]:
    visual = gallery in ("image", "video")
    controls = []
    # Jina changes the adapter or prefix. CLIP/CLAP ignore metadata edits,
    # but prepending the literal instruction changes their input tokens.
    interventions: dict[str, tuple[str, ...]] = dict.fromkeys(
        ("nano", "small"), ("no_prefix", "matching", "both")
    )
    if gallery in ("image", "audio"):
        interventions["clip" if visual else "clap"] = ("P1", "prefix")
    for model, arms in interventions.items():
        with np.load(directory / f"{model}-{key}.npz", allow_pickle=False) as data:
            default = data["D_score" if visual else "ndcg_D"]
            for arm in arms:
                score = data[f"{arm}_score" if visual else f"ndcg_{arm}"]
                if visual:
                    distance = data[
                        "prefix_shift" if arm == "prefix" else f"{arm}_vs_D"
                    ]
                else:
                    distance = data[f"dist_{arm}_D"]
                _check_vectors(n, default, score, distance)
                controls.append(
                    {
                        "task": task,
                        "gallery": gallery,
                        "model": models[model],
                        "intervention": "metadata_only" if arm == "P1" else arm,
                        "queries": n,
                        "cosine_distance_vs_default": float(distance.mean(dtype=float)),
                        "ndcg10_minus_default": float(
                            (score.astype(float) - default).mean()
                        ),
                    }
                )
    return controls


def _text_queries(
    root: Path, study: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the visual and text/audio archives, which use different field names."""
    models = {key: spec["id"] for key, spec in study["models"].items()}
    models["clap"] = "laion/clap-htsat-unfused"
    rows, controls = [], []
    for gallery, tasks in _GALLERIES.items():
        visual = gallery in ("image", "video")
        directory = (root if visual else root / "text-audio") / "evidence"
        for key in tasks:
            if visual:
                spec = study["tasks"][key]
                task, n = spec["id"], spec["n_queries"]
            else:
                spec = json.loads((directory / f"gemma-{key}.json").read_text())
                task, n = spec["task"], spec["n"]

            for model in ("gemma", "qwen") if visual else ("gemma",):
                with np.load(
                    directory / f"{model}-{key}.npz", allow_pickle=False
                ) as data:
                    if data["cluster"].shape != (n,):
                        raise ValueError(
                            f"Unexpected query count for {model} on {task}"
                        )
                    scores = {
                        arm: data[f"{arm}_score" if visual else f"ndcg_{arm}"]
                        for arm in ("D", "P0", "P1", "P2", "P3", "P4")
                    }
                    result = summarize_prompts(
                        scores,
                        data["P1_vs_P0" if visual else "dist_P1_P0"],
                        data["P2_loss" if visual else "lost_P2_P1"],
                        data["P2_top1" if visual else "top1_P2_P1"],
                        data["cluster"],
                    )
                    rows.append(
                        dict(task=task, gallery=gallery, model=models[model], **result)
                    )

            controls.extend(_controls(directory, task, key, gallery, n, models))
    return rows, controls


def _coco_directions(root: Path) -> list[dict[str, Any]]:
    """Keep the six matched directions separate from the larger text-query tasks."""
    directory = root / "coco-modal-equiv/evidence"
    ids = json.loads((directory / "i2t.json").read_text())["ids"]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique COCOModalEquiv source IDs")
    n = len(ids)
    rng = np.random.default_rng(5363)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=20_000) / n
    rows = []
    for key in ("i2t", "i2a_h", "i2a_s", "t2i", "a2i_h", "a2i_s"):
        info = json.loads((directory / f"{key}.json").read_text())
        if info["ids"] != ids:
            raise ValueError(f"Mismatched COCOModalEquiv source IDs for {key}")
        # The task sentence uses “caption” (G) for text and “spoken caption” (S) for audio.
        family = info["task_prompt"][0]
        with np.load(directory / f"{key}.npz", allow_pickle=False) as data:
            scores = {"D": data["n_D"], "P0": data["n_E"]}
            scores.update({f"P{i}": data[f"n_{family}{i}"] for i in range(1, 5)})
            first, second = data[f"top_{family}1"], data[f"top_{family}2"]
            for top in (first, second):
                if top.shape != (n, 10) or np.any(
                    np.diff(np.sort(top, axis=1), axis=1) == 0
                ):
                    raise ValueError(
                        f"Expected ten distinct top results per query for {key}"
                    )
            overlap = (first[:, :, None] == second[:, None, :]).any(axis=2).sum(axis=1)
            result = summarize_prompts(
                scores,
                data[f"shift_{family}1_E"],
                10 - overlap,
                first[:, 0] != second[:, 0],
                np.arange(n),
                source_weights=weights,
            )
            # Average within source before resampling the 120 matched sources.
            generic = np.stack([data[f"n_G{i}"] for i in range(1, 5)])
            spoken = np.stack([data[f"n_S{i}"] for i in range(1, 5)])
            _check_vectors(n, *generic, *spoken)
            effect = (spoken.astype(float) - generic).mean(axis=0)
            ci = np.percentile(weights @ effect, [2.5, 97.5])
            rows.append(
                {
                    "task": info["task"],
                    "model": info["model"],
                    "family": family,
                    "spoken_minus_generic": float(effect.mean()),
                    "spoken_minus_generic_ci95": ci.tolist(),
                    "generic_minus_default": float(
                        generic.mean(dtype=float) - scores["D"].mean(dtype=float)
                    ),
                    **result,
                }
            )
    return rows


def _figure(rows: list[dict[str, Any]], model: str, path: Path) -> None:
    """Plot EmbeddingGemma 2 on all twelve text-query tasks."""
    import matplotlib.pyplot as plt

    rows = [row for row in rows if row["model"] == model]
    y = np.arange(len(rows))
    fig, (shift, gain, ranks) = plt.subplots(
        1, 3, figsize=(11, 5.6), sharey=True, layout="constrained"
    )
    shift.set_yticks(y, [row["task"] for row in rows])
    shift.invert_yaxis()
    shift.barh(y, [row["p1_vs_empty_cosine_distance"] for row in rows], color="#35659d")
    shift.set_xlabel("Cosine distance (P1 vs empty)")
    gain.axvline(0, color="0.6", lw=1)
    for offset, ref, color in [
        (-0.14, "empty", "#35659d"),
        (0.14, "default", "#b74e1a"),
    ]:
        key = f"p1_minus_{ref}"
        bounds = 100 * np.array([row[key + "_ci95"] for row in rows])
        gain.hlines(y + offset, bounds[:, 0], bounds[:, 1], color=color)
        gain.scatter(
            [100 * row[key] for row in rows], y + offset, s=16, color=color, label=ref
        )
    gain.set_xlabel("P1 − baseline (nDCG@10 points)")
    gain.legend(title="Baseline", fontsize=8)
    ranks.barh(
        y, [100 * row["p2_vs_p1_top10_set_changed"] for row in rows], color="#25776f"
    )
    ranks.set(xlim=(0, 100), xlabel="Top-10 set changed (P2 vs P1, %)")
    fig.suptitle("EmbeddingGemma 2 · Text queries across four gallery modalities")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--observations",
        type=Path,
        required=True,
        help="Local moeb-visual-prompts checkout",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON")
    parser.add_argument(
        "--figure", type=Path, help="Optional text-query plot (PDF or PNG)"
    )
    args = parser.parse_args()
    study = json.loads((args.observations / "config/study.json").read_text())
    rows, controls = _text_queries(args.observations, study)
    report = {
        "text_queries": rows,
        "controls": controls,
        "coco_modal_equiv": _coco_directions(args.observations),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.figure:
        _figure(rows, study["models"]["gemma"]["id"], args.figure)


if __name__ == "__main__":
    main()
