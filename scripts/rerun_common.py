"""Shared pieces of the two rerun scripts (speed_sampling_test.py, probe_shots_knn.py). Nothing here starts a run.

* MODELS: mteb name -> (venv key of <mteb repo>/.venv-cinematic-<key>, encode batch size), copied from
  $MTEB_REPO/scripts/run_cinematic_tasks_slurm.sh (MODELS array), so the reruns use the same environments as the paper runs.
* eval_seconds(): the stored `evaluation_time` of a (model, task) result JSON in $MTEB_RESULTS_CACHE (default .cache/results-video-cinematics/results, read-only), the basis
  of the cost estimates. It is wall time of the whole task (remote clip download + decoding + encoding + probe fitting) on the cluster GPU
  used then; the random encoder takes ~1,240 s on CameraBenchSpeedProbe, so a large share is data loading, not GPU compute.
"""
import glob
import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # same as common.ROOT; no third-party imports here so --help/--dry-run work with any python3

MTEB_REPO = os.environ.get("MTEB_REPO", str(ROOT.parent))  # root of the mteb checkout; default: parent of this scripts/ folder
RES = Path(os.environ.get("MTEB_RESULTS_CACHE", str(ROOT / ".cache" / "results-video-cinematics" / "results")))  # stored paper results (read-only)
DESC = f"{MTEB_REPO}/mteb/descriptive_stats"
MODELS = {
    "facebook/pe-av-small": ("video-tf5", 4),
    "facebook/pe-av-base": ("video-tf5", 4),
    "facebook/pe-av-large": ("video-tf5", 2),
    "Haon-Chen/e5-omni-7B": ("e5-omni-7b", 4),
    "Tevatron/OmniEmbed-v0.1": ("omni-embed-v01", 2),
    "google/videoprism-lvt-large-f8r288": ("video-tf5", 4),
    "OpenGVLab/InternVideo2-CLIP-1B-224p-f8": ("video-tf4x", 2),
    "microsoft/xclip-base-patch32": ("video-tf4x", 16),
    "Qwen/Qwen3-VL-Embedding-8B": ("qwen3-vl-8b", 4),
}


def eval_seconds(model: str, task: str):
    f = glob.glob(str(RES / model.replace("/", "__") / "*" / f"{task}.json"))
    if not f:
        return None
    return json.load(open(f[0])).get("evaluation_time")


def label_counts(task: str, split: str):
    f = glob.glob(f"{DESC}/**/{task}.json", recursive=True)
    d = json.load(open(f[0]))
    return {k: v["count"] for k, v in d[split]["label_statistics"]["labels"].items()}


def simulated_union(task: str, k: int = 8, n_exp: int = 10, seed: int = 42) -> int:
    """Size of the union of mteb's n_exp undersampled support sets (cap k per label, RandomState(seed), cumulative reshuffle),
    on a synthetic train order with the real label counts. The real order differs, so this is an estimate of how many train clips the
    stored runs encoded (needed to scale stored timings to a full-pool encode)."""
    import numpy as np
    counts = label_counts(task, "train")
    labels = [lab for lab, c in counts.items() for _ in range(c)]
    idxs = list(range(len(labels)))
    union = set()
    for _ in range(n_exp):
        np.random.RandomState(seed).shuffle(idxs)
        cnt = defaultdict(int); sel = []
        for i in idxs:
            if cnt[labels[i]] < k:
                sel.append(i); cnt[labels[i]] += 1
                if len(sel) == len(counts) * k:
                    break
        union |= set(sel)
    return len(union)


def n_items(task: str, split: str) -> int:
    return sum(label_counts(task, split).values())
