"""B2. Shots curve and kNN on the four class-balanced CameraBench probes, from embeddings cached once.

Tasks (single-label, macro recall, class-balanced support sets): CameraBenchSteadinessProbe, CameraBenchSpeedProbe,
CameraBenchRotationSingleTagProbe, CameraBenchTranslationSingleTagProbe.
Models (6, plus an optional 7th): Tevatron/OmniEmbed-v0.1 (best nine-probe mean), Haon-Chen/e5-omni-7B, facebook/pe-av-base (best on Speed),
google/videoprism-lvt-large-f8r288, OpenGVLab/InternVideo2-CLIP-1B-224p-f8, microsoft/xclip-base-patch32; optional Qwen/Qwen3-VL-Embedding-8B
(about 4x slower than the others in the stored runs).

Step 1 (GPU, once per model x task): --embed encodes the FULL train pool and the full test split with the model's default (paper) settings
through mteb's own dataloader and model.encode (the calls of AbsTaskClassification._evaluate_subset), and saves
<cache>/<model>__<task>.npz (X_train, y_train, X_test, y_test, label names, mteb version). Only the train items beyond the union of the 10
stored 8-shot draws are new work.
Step 2 (CPU, offline): --fit refits from the cache: LogisticRegression(max_iter=100) as mteb, with support sets drawn by mteb's own
_undersample_indices (seed 42, cumulative reshuffle, cap k per label) for k in {8, 16, 32} and the full train pool (all items, natural
prior, so no longer class-balanced), 10 draws each (the full pool is one deterministic fit); plus kNN (cosine, k in {1, 5, 15}) on the same
support sets. Metric: macro recall (balanced accuracy) on the fixed test split, x100; also accuracy. Also reports, per k, the between-model
SD, mean per-draw SD and the reliability 1 - mean(SE^2)/var(means) as in probe_reliability.py, and checks that k=8 / logistic reproduces
the stored per-experiment recall in the result JSONs (same draws, so it should match to float precision if embeddings are deterministic).
Writes data/probe_shots_knn.json.

Usage:
  <mteb venv python> probe_shots_knn.py --dry-run         # needs numpy; plan, commands, cost estimate; nothing runs
  <mteb>/.venv-cinematic-<key>/bin/python probe_shots_knn.py --embed -m MODEL -t TASK -o CACHE_DIR [--batch-size B]
  $MTEB_REPO/.venv/bin/python probe_shots_knn.py --fit CACHE_DIR
Run --embed from the mteb checkout (branch feat/cinematic-camera-tasks) with PYTHONPATH=<mteb repo>, as run_frame_sweep.py does.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from rerun_common import MODELS, MTEB_REPO, RES, eval_seconds, n_items, simulated_union  # noqa: E402

TASKS = ["CameraBenchSteadinessProbe", "CameraBenchSpeedProbe", "CameraBenchRotationSingleTagProbe", "CameraBenchTranslationSingleTagProbe"]
B2_MODELS = ["Tevatron/OmniEmbed-v0.1", "Haon-Chen/e5-omni-7B", "facebook/pe-av-base", "google/videoprism-lvt-large-f8r288",
             "OpenGVLab/InternVideo2-CLIP-1B-224p-f8", "microsoft/xclip-base-patch32"]
OPTIONAL = ["Qwen/Qwen3-VL-Embedding-8B"]
SHOTS = [8, 16, 32, "full"]
KNN_K = [1, 5, 15]
N_DRAWS = 10
SEED = 42


def embed(a):
    import numpy as np
    import mteb
    from mteb._create_dataloaders import create_dataloader
    _, batch = MODELS[a.model]
    b = a.batch_size or batch
    task = mteb.get_task(a.task)
    task.load_data()
    ds = task.dataset["default"] if "default" in task.dataset else task.dataset
    model = mteb.get_model(a.model, device="cuda")
    out = {}
    for split in ("train", "test"):
        dl = create_dataloader(ds[split], task_metadata=task.metadata, input_column=task.input_column_name, batch_size=b)
        X = model.encode(dl, task_metadata=task.metadata, hf_split=split, hf_subset="default", batch_size=b)
        out[f"X_{split}"] = np.asarray(X, dtype=np.float32)
        out[f"y_{split}"] = np.asarray(ds[split][task.label_column_name])
    names = ds["train"].features[task.label_column_name].names
    a.output_folder.mkdir(parents=True, exist_ok=True)
    f = a.output_folder / f"{a.model.replace('/', '__')}__{a.task}.npz"
    np.savez_compressed(f, **out, label_names=np.array(names), mteb_version=np.array(mteb.__version__))
    print("saved", f, {k: v.shape for k, v in out.items()})


def draws(task_obj, y, k):
    """mteb's support sets with cap k (same RNG as the stored runs when k = 8)."""
    task_obj.samples_per_label = k
    idxs, sel = None, []
    for i in range(N_DRAWS):
        idxs, s = task_obj._undersample_indices(list(y), idxs, experiment_num=i)
        sel.append(list(s))
    return sel


def fit(a):
    import numpy as np
    import mteb
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, recall_score
    from sklearn.neighbors import KNeighborsClassifier
    res = {"script": "probe_shots_knn.py --fit", "seed": SEED, "n_draws": N_DRAWS, "shots": SHOTS, "knn_k": KNN_K,
           "inputs": [str(p) for p in sorted(Path(a.fit).glob("*.npz"))], "units": "macro recall x100 (accuracy also given)",
           "caveat": "Fixed test split: support-set noise only, no test-item sampling noise. 'full' uses the whole train pool with its natural "
                     "class prior (not balanced), a different protocol from k-shot.", "per_task": {}}
    for f in sorted(Path(a.fit).glob("*.npz")):
        model, task = f.stem.split("__")[0] + "/" + f.stem.split("__")[1], f.stem.split("__")[2]
        z = np.load(f)
        Xtr, ytr, Xte, yte = z["X_train"], z["y_train"], z["X_test"], z["y_test"]
        tobj = mteb.get_task(task)
        cell = {}
        for k in SHOTS:
            sels = [list(range(len(ytr)))] if k == "full" else draws(tobj, ytr, k)
            for clf_name, make in [("logreg", lambda: LogisticRegression(max_iter=100))] + \
                                  [(f"knn{kk}", (lambda kk=kk: KNeighborsClassifier(n_neighbors=kk, metric="cosine"))) for kk in KNN_K]:
                rec, acc = [], []
                for s in sels:
                    if clf_name.startswith("knn") and int(clf_name[3:]) > len(s):
                        continue
                    p = make().fit(Xtr[s], ytr[s]).predict(Xte)
                    rec.append(100 * recall_score(yte, p, average="macro")); acc.append(100 * accuracy_score(yte, p))
                if rec:
                    cell[f"{clf_name}@{k}"] = {"recall_mean": float(np.mean(rec)), "recall_sd": float(np.std(rec, ddof=1)) if len(rec) > 1 else 0.0,
                                               "n": len(rec), "accuracy_mean": float(np.mean(acc)), "support_size": [len(s) for s in sels][:1]}
        stored = glob.glob(str(RES / model.replace("/", "__") / "*" / f"{task}.json"))
        if stored:
            d = json.load(open(stored[0]))
            ex = [e["recall"] * 100 for e in d["scores"]["test"][0]["scores_per_experiment"]]
            cell["check_stored_8shot_recall"] = {"stored_mean": float(np.mean(ex)), "refit_mean": cell["logreg@8"]["recall_mean"]}
        res["per_task"].setdefault(task, {})[model] = cell
        print(task, model, {kk: round(v["recall_mean"], 2) for kk, v in cell.items() if "recall_mean" in v})
    summ = {}
    for task, per in res["per_task"].items():
        keys = set.intersection(*[set(k for k in c if "@" in k) for c in per.values()])
        for key in sorted(keys):
            m = np.array([per[mm][key]["recall_mean"] for mm in per]); sd = np.array([per[mm][key]["recall_sd"] for mm in per])
            n = np.array([per[mm][key]["n"] for mm in per]); se2 = (sd ** 2) / n
            summ.setdefault(task, {})[key] = {"n_models": len(m), "sd_between": float(np.std(m, ddof=1)), "mean_draw_sd": float(sd.mean()),
                                              "reliability": float(1 - se2.mean() / np.var(m, ddof=1)) if len(m) > 2 else None,
                                              "best_model": list(per)[int(m.argmax())], "median": float(np.median(m))}
    res["summary"] = summ
    p = Path(a.out) if a.out else ROOT / "data" / "probe_shots_knn.json"
    p.write_text(json.dumps(res, indent=1) + "\n"); print("  ->", p)


def dry_run(a):
    print(__doc__.split("Usage:")[0])
    tot = tot_opt = 0.0
    print(f"{'model':40s} {'task':38s} {'stored h':>8s} {'scale':>6s} {'est h':>6s}")
    for m in B2_MODELS + OPTIONAL:
        for t in TASKS:
            s = eval_seconds(m, t) or float("nan")
            te, tr = n_items(t, "test"), n_items(t, "train")
            u = simulated_union(t)
            scale = (te + tr) / (te + u)  # stored run encoded test + union of the 10 draws; the cache run encodes test + full pool
            est = s * scale / 3600
            if m in OPTIONAL:
                tot_opt += est
            else:
                tot += est
            print(f"{m:40s} {t:38s} {s/3600:8.2f} {scale:6.2f} {est:6.2f}")
    print(f"\nEstimate: {tot:.1f} GPU-hours for the 6 models x 4 tasks (stored evaluation_time scaled by encoded items; wall time incl. "
          f"clip download/decoding, so an upper bound on GPU compute), +{tot_opt:.1f} h for the optional Qwen3-VL-Embedding-8B. "
          "The --fit step is CPU, minutes.")
    print("\nCommands (from the mteb repo root, PYTHONPATH=$PWD):")
    for m in B2_MODELS:
        key, _ = MODELS[m]
        for t in TASKS:
            print(f"  .venv-cinematic-{key}/bin/python {ROOT}/probe_shots_knn.py --embed -m {m} -t {t} -o $RESULTS_DIR/probe-emb-cache")
    print(f"  {MTEB_REPO}/.venv/bin/python {ROOT}/probe_shots_knn.py --fit $RESULTS_DIR/probe-emb-cache")
    print("Nothing was launched (dry run).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--embed", action="store_true")
    g.add_argument("--fit", metavar="CACHE_DIR")
    ap.add_argument("-m", "--model", choices=B2_MODELS + OPTIONAL)
    ap.add_argument("-t", "--task", choices=TASKS)
    ap.add_argument("-o", "--output-folder", type=Path)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--out", help="output JSON for --fit (default data/probe_shots_knn.json)")
    a = ap.parse_args()
    if a.dry_run:
        dry_run(a)
    elif a.embed:
        if not (a.model and a.task and a.output_folder):
            ap.error("--embed needs -m, -t and -o")
        embed(a)
    else:
        fit(a)


if __name__ == "__main__":
    main()
