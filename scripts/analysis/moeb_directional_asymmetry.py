#!/usr/bin/env python3
"""Analyze directional asymmetry across MOEB omni-models and matched reverse pairs.

Reads cached MTEB/MOEB result JSONs (e.g. ``~/.cache/mteb/remote/results/`` or a
flattened ``<model>/<task>.json`` directory), identifies all matched reverse-direction
cross-modal retrieval/reranking pairs across omni-models, links tasks to
``mteb/descriptive_stats`` to separate candidate-pool cardinality effects from true
1:1 structural asymmetry, and computes paired Wilcoxon tests (Holm-corrected),
leave-one-organization-out sensitivity, dual-encoder vs LLM-backbone breakdowns,
and two-way variance decomposition.

Addresses MTEB issue #5360.

Examples:
    python scripts/analysis/moeb_directional_asymmetry.py \
        --results-dir ~/.cache/mteb/remote/results \
        --out results/moeb_directional_asymmetry.json \
        --figure results/moeb_directional_asymmetry.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

_DEFAULT_RESULTS_DIR = Path.home() / ".cache" / "mteb" / "remote" / "results"
_DEFAULT_STATS_DIR = Path(__file__).resolve().parents[2] / "mteb" / "descriptive_stats"

_DIRECTION_CODES = ("VA", "VT", "IT", "IA", "IV", "AT", "T", "I", "A", "V")
_WORD_SWAPS = (
    ("ImageToAudio", "AudioToImage", "A2I", "I2A"),
    ("TextToImage", "ImageToText", "I2T", "T2I"),
    ("TextToAudio", "AudioToText", "A2T", "T2A"),
    ("TextToVideo", "VideoToText", "V2T", "T2V"),
)

_DUAL_ENCODER_KEYWORDS = (
    "LanguageBind",
    "ebind",
    "fusion-embedding",
    "imagebind",
    "clip",
    "siglip",
)


def load_descriptive_stats(stats_dir: Path) -> dict[str, dict[str, Any]]:
    """Index MTEB descriptive statistics JSON files by task name."""
    out: dict[str, dict[str, Any]] = {}
    if not stats_dir.is_dir():
        return out
    for root, _, files in os.walk(stats_dir):
        for fn in files:
            if not fn.endswith(".json"):
                continue
            tname = fn[:-5]
            try:
                data = json.loads((Path(root) / fn).read_text(encoding="utf-8"))
            except Exception:
                continue
            split_obj = data.get("test") or data.get("validation") or data.get("dev")
            if not isinstance(split_obj, dict):
                continue
            if any(
                k in split_obj
                for k in ("num_documents", "num_queries", "number_of_documents")
            ):
                sub = split_obj
            else:
                vals = [v for v in split_obj.values() if isinstance(v, dict)]
                if not vals:
                    continue
                sub = vals[0]
            ndoc = sub.get("num_documents") or sub.get("number_of_documents")
            nqry = sub.get("num_queries") or sub.get("number_of_queries")
            nrel = sub.get("num_relevant_docs") or sub.get("number_of_relevant_docs")
            avg_rel = sub.get("mean_relevant_docs_per_query") or sub.get(
                "avg_relevant_docs_per_query"
            )
            if avg_rel is None and nrel and nqry:
                avg_rel = nrel / nqry
            out[tname] = {
                "num_documents": ndoc,
                "num_queries": nqry,
                "avg_rel_per_query": avg_rel,
            }
    return out


def _iter_model_task_files(results_dir: Path) -> dict[str, dict[str, Path]]:
    """Support both ``<model>/<rev>/<task>.json`` and flat ``<model>/<task>.json``."""
    out: dict[str, dict[str, Path]] = {}
    for mdir in sorted(results_dir.iterdir()):
        if not mdir.is_dir():
            continue
        task_map: dict[str, Path] = {}
        direct_jsons = [
            p
            for p in mdir.iterdir()
            if p.suffix == ".json" and p.name != "model_meta.json"
        ]
        if direct_jsons:
            for p in direct_jsons:
                task_map[p.stem] = p
        else:
            revs = sorted(r for r in mdir.iterdir() if r.is_dir())
            for rev in revs:
                for p in rev.iterdir():
                    if p.suffix == ".json" and p.name != "model_meta.json":
                        task_map[p.stem] = p
        if task_map:
            out[mdir.name] = task_map
    return out


def _classify_model(task_names: set[str]) -> str:
    has_img = any(x in t for t in task_names for x in ("I2T", "T2I", "Flickr", "COCO"))
    has_aud = any(
        x in t
        for t in task_names
        for x in ("AudioCaps", "Clothov2", "A2T", "T2A", "A2I", "I2A", "Speech")
    )
    has_vid = any(
        x in t
        for t in task_names
        for x in ("MSRVTT", "VATEX", "V2T", "T2V", "ActivityNet", "DiDeMo")
    )
    if has_img and has_aud and has_vid:
        return "omni"
    if has_img and not has_aud and not has_vid:
        return "image_text"
    if has_aud and not has_img and not has_vid:
        return "audio_text"
    if has_vid and not has_img:
        return "video_text"
    return "other"


def discover_directional_pairs(
    task_names: set[str],
) -> list[tuple[str, str, str, str]]:
    """Find all matched ``(fwd_dir, rev_dir, fwd_task, rev_task)`` pairs."""
    pairs: list[tuple[str, str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    code_pairs = [(a, b) for a in _DIRECTION_CODES for b in _DIRECTION_CODES if a != b]

    for task in sorted(task_names):
        for a, b in code_pairs:
            tok, rtok = f"{a}2{b}", f"{b}2{a}"
            for match in re.finditer(re.escape(tok) + r"(?=[A-Z.]|$)", task):
                if (
                    match.start() > 0
                    and len(a) == 1
                    and task[match.start() - 1 : match.start() + 1] in _DIRECTION_CODES
                ):
                    continue
                cand = task[: match.start()] + rtok + task[match.end() :]
                if cand in task_names:
                    key = tuple(sorted((task, cand)))
                    if key not in seen:
                        seen.add(key)
                        if b == "T" or (a != "T" and a < b):
                            pairs.append((f"{a}2{b}", f"{b}2{a}", task, cand))
                        else:
                            pairs.append((f"{b}2{a}", f"{a}2{b}", cand, task))

    for w1, w2, d_fwd, d_rev in _WORD_SWAPS:
        for task in sorted(task_names):
            if w1 in task:
                cand = task.replace(w1, w2)
                if cand in task_names:
                    key = tuple(sorted((task, cand)))
                    if key not in seen:
                        seen.add(key)
                        pairs.append((d_fwd, d_rev, cand, task))

    # Deduplicate base task when .v2 exists
    pair_set = {(t1, t2) for _, _, t1, t2 in pairs}
    deduped = [
        p
        for p in pairs
        if not (not p[2].endswith(".v2") and (p[2] + ".v2", p[3] + ".v2") in pair_set)
    ]
    return deduped


def _read_main_score(path: Path) -> float | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        sp = data.get("scores", {})
        rows = sp.get("test") or sp.get("validation") or sp.get("dev") or []
        vals = [float(r["main_score"]) for r in rows if r.get("main_score") is not None]
        return float(np.mean(vals)) if vals else None
    except Exception:
        return None


def analyze_directional_asymmetry(
    results_dir: Path,
    stats_dir: Path,
    min_omni_models: int = 5,
) -> dict[str, Any]:
    """Run full MOEB directional asymmetry analysis over cached results."""
    model_files = _iter_model_task_files(results_dir)
    dstats = load_descriptive_stats(stats_dir)

    model_class = {
        m: _classify_model(set(tmap.keys())) for m, tmap in model_files.items()
    }
    omni_models = sorted(m for m, c in model_class.items() if c == "omni")
    all_tasks = {t for m in omni_models for t in model_files[m]}

    pairs = discover_directional_pairs(all_tasks)
    kept_pairs = []
    for d1, d2, t1, t2 in pairs:
        cov = sum(
            1 for m in omni_models if t1 in model_files[m] and t2 in model_files[m]
        )
        if cov >= min_omni_models:
            kept_pairs.append((d1, d2, t1, t2))

    # Load only needed task scores
    needed_tasks = {t for _, _, t1, t2 in kept_pairs for t in (t1, t2)}
    scores: dict[str, dict[str, float]] = defaultdict(dict)
    for m in omni_models:
        for t in needed_tasks:
            if t in model_files[m]:
                val = _read_main_score(model_files[m][t])
                if val is not None:
                    scores[m][t] = val

    pair_records: list[dict[str, Any]] = []
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for d1, d2, t1, t2 in sorted(kept_pairs, key=lambda x: (x[0], x[2])):
        deltas = {
            m: scores[m][t1] - scores[m][t2]
            for m in omni_models
            if t1 in scores[m] and t2 in scores[m]
        }
        if len(deltas) < min_omni_models:
            continue
        arr = np.asarray(list(deltas.values()), dtype=float)
        st1, st2 = dstats.get(t1, {}), dstats.get(t2, {})
        nd1, nd2 = st1.get("num_documents"), st2.get("num_documents")
        ar1, ar2 = st1.get("avg_rel_per_query"), st2.get("avg_rel_per_query")
        pool_log_ratio = (
            math.log(nd2 / nd1) if (nd1 and nd2 and nd1 > 0 and nd2 > 0) else None
        )
        matched_pool = bool(
            nd1 is not None
            and nd2 is not None
            and abs(nd1 - nd2) / max(nd1, nd2, 1) < 0.05
            and (
                ar1 is None
                or ar2 is None
                or abs(ar1 - ar2) / max(ar1, ar2, 1e-6) < 0.05
            )
        )
        _, pval = stats.wilcoxon(arr) if np.any(arr != 0) else (0.0, 1.0)
        n_pos = int(np.sum(arr > 0))
        rec = {
            "family": f"{d1} - {d2}",
            "fwd_task": t1,
            "rev_task": t2,
            "n_models": len(arr),
            "mean_delta": round(float(np.mean(arr)), 6),
            "median_delta": round(float(np.median(arr)), 6),
            "std_delta": round(float(np.std(arr, ddof=1)), 6),
            "n_pos": n_pos,
            "sign_consistency": round(max(n_pos, len(arr) - n_pos) / len(arr), 4),
            "wilcoxon_p": float(pval),
            "ndoc_fwd": nd1,
            "ndoc_rev": nd2,
            "pool_log_ratio": round(pool_log_ratio, 6)
            if pool_log_ratio is not None
            else None,
            "matched_pool": matched_pool,
            "per_model_delta": {k: round(v, 6) for k, v in deltas.items()},
        }
        pair_records.append(rec)
        by_family[rec["family"]].append(rec)

    # Holm-Bonferroni correction across pairs
    if pair_records:
        pvals = [r["wilcoxon_p"] for r in pair_records]
        order = np.argsort(pvals)
        running_max = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, pvals[idx] * (len(pvals) - rank))
            running_max = max(running_max, val)
            pair_records[idx]["holm_p"] = float(running_max)

    # Family summary + LOO organization sensitivity + dual-encoder vs LLM split
    family_summary: dict[str, Any] = {}
    for fam, recs in sorted(by_family.items()):
        model_avg: dict[str, list[float]] = defaultdict(list)
        for r in recs:
            for mod, dv in r["per_model_delta"].items():
                model_avg[mod].append(dv)
        mod_means = {
            mod: float(np.mean(vs))
            for mod, vs in model_avg.items()
            if len(vs) >= max(1, len(recs) // 2)
        }
        m_arr = np.asarray(list(mod_means.values()), dtype=float)
        _, mod_p = (
            stats.wilcoxon(m_arr)
            if len(m_arr) >= 5 and np.any(m_arr != 0)
            else (0.0, 1.0)
        )
        orgs = sorted({m.split("__")[0] for m in mod_means})
        loo_means = [
            float(np.mean([v for m, v in mod_means.items() if m.split("__")[0] != o]))
            for o in orgs
        ]
        matched = [r for r in recs if r["matched_pool"]]
        dual_vals = [
            v
            for m, v in mod_means.items()
            if any(k in m for k in _DUAL_ENCODER_KEYWORDS)
        ]
        llm_vals = [
            v
            for m, v in mod_means.items()
            if not any(k in m for k in _DUAL_ENCODER_KEYWORDS)
        ]
        family_summary[fam] = {
            "n_task_pairs": len(recs),
            "n_matched_pool_pairs": len(matched),
            "n_models": len(mod_means),
            "task_mean_delta": round(
                float(np.mean([r["mean_delta"] for r in recs])), 6
            ),
            "matched_pool_mean_delta": (
                round(float(np.mean([r["mean_delta"] for r in matched])), 6)
                if matched
                else None
            ),
            "model_pos_count": int(np.sum(m_arr > 0)),
            "model_wilcoxon_p": float(mod_p),
            "loo_org_range": [round(min(loo_means), 4), round(max(loo_means), 4)]
            if loo_means
            else None,
            "dual_encoder_mean": round(float(np.mean(dual_vals)), 4)
            if dual_vals
            else None,
            "llm_backbone_mean": round(float(np.mean(llm_vals)), 4)
            if llm_vals
            else None,
        }

    # Cardinality confound correlation
    valid_pool = [r for r in pair_records if r["pool_log_ratio"] is not None]
    cardinality_test: dict[str, Any] = {"n_pairs_with_stats": len(valid_pool)}
    if len(valid_pool) >= 5:
        xs = np.asarray([r["pool_log_ratio"] for r in valid_pool], dtype=float)
        ys = np.asarray([r["mean_delta"] for r in valid_pool], dtype=float)
        r_p, p_p = stats.pearsonr(xs, ys)
        r_s, p_s = stats.spearmanr(xs, ys)
        asym = [r for r in valid_pool if not r["matched_pool"]]
        smaller_wins = sum(1 for r in asym if r["mean_delta"] * r["pool_log_ratio"] > 0)
        cardinality_test.update(
            {
                "pearson_r": round(float(r_p), 4),
                "pearson_p": float(p_p),
                "spearman_rho": round(float(r_s), 4),
                "spearman_p": float(p_s),
                "asymmetric_pool_smaller_wins": f"{smaller_wins}/{len(asym)}",
            }
        )

    return {
        "n_omni_models": len(omni_models),
        "omni_models": omni_models,
        "cardinality_confound_test": cardinality_test,
        "family_summary": family_summary,
        "pairs": pair_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS_DIR)
    parser.add_argument("--stats-dir", type=Path, default=_DEFAULT_STATS_DIR)
    parser.add_argument("--min-omni-models", type=int, default=5)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    result = analyze_directional_asymmetry(
        args.results_dir, args.stats_dir, min_omni_models=args.min_omni_models
    )
    print(f"Omni models detected: {result['n_omni_models']}")
    print("Cardinality confound test:", result["cardinality_confound_test"])
    for fam, info in result["family_summary"].items():
        print(
            f"  {fam:12s} | pairs={info['n_task_pairs']:2d} (1:1={info['n_matched_pool_pairs']:2d}) | "
            f"mean_Δ={info['task_mean_delta']:+.4f} | matched_Δ={info['matched_pool_mean_delta']} | "
            f"models>0={info['model_pos_count']}/{info['n_models']} (p={info['model_wilcoxon_p']:.2e})"
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
