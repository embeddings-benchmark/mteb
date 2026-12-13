"""Run one Cinematic task on one model and save the predictions (error analysis, Sec. 4.6 of the paper).

  python run_cinematic_predictions.py -m Haon-Chen/e5-omni-7B -t CameraBenchSteadinessProbe -o /home/niklas/isaac/predictions-cinematics --batch-size 4
  python run_cinematic_predictions.py -m mteb/baseline-random-encoder -t CameraBenchSteadinessProbe -o /tmp/pred --device cpu

Same defaults as the main runs (8 examples per class, 10 experiments), so the saved errors match the reported scores.
Layout under -o:
  results/<model>/<rev>/<Task>.json            fresh ResultCache; the main results folder is never touched
  predictions/<model-slug>/<Task>_predictions.json   mteb's prediction_folder output (probes: 10 lists of predicted labels in
                                               eval order; retrieval and caption swap: {query_id: {doc_id: score}})
  predictions/<model-slug>/<Task>_scores.json  multilabel probes only: the 10 (n_test x n_labels) probability matrices
                                               that the LRAP is computed from (mteb saves only thresholded predictions)
  manifest.jsonl                               one line per finished (model, task): score, mteb version, commit, files
The multilabel patch is done here by wrapping MultilabelClassification._calculate_scores, so mteb itself is not edited.
Gold labels and ids are written separately by write_gold.py (CPU, no model).
"""
import argparse, json, os, subprocess, time
from pathlib import Path

import numpy as np


def slug(name: str) -> str:
    return name.replace("/", "__")


def patch_multilabel_scores(collector: list):
    from mteb.abstasks import multilabel_classification as mc
    from sklearn.multioutput import MultiOutputClassifier

    cls = mc.AbsTaskMultilabelClassification
    original = cls._calculate_scores

    def wrapped(self, y_test, y_pred, x_test_embedding, current_classifier):
        if isinstance(current_classifier, MultiOutputClassifier):
            proba = current_classifier.predict_proba(x_test_embedding)
            collector.append(np.stack([p[:, 1] for p in proba], axis=1).round(5).tolist())
        return original(self, y_test, y_pred, x_test_embedding, current_classifier)

    cls._calculate_scores = wrapped


def truncate_ranked(path: Path, top_k: int) -> bool:
    """Retrieval / swap predictions are {subset: {split: {query: {doc: score}}}} over ALL candidates (200+ MB per task).
    Keep the top_k documents per query (ties by document order). Gold ranks beyond top_k are recovered as "not in top k"."""
    d = json.loads(path.read_text())
    changed = False
    for sub, v in d.items():
        if not isinstance(v, dict) or sub == "mteb_model_meta":
            continue
        for split, q in v.items():
            if not (isinstance(q, dict) and q and all(isinstance(x, dict) for x in q.values())):
                continue
            for qid, docs in q.items():
                if len(docs) > top_k:
                    q[qid] = dict(sorted(docs.items(), key=lambda kv: -kv[1])[:top_k])
                    changed = True
    if changed:
        path.write_text(json.dumps(d, separators=(",", ":")))
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("-t", "--task", required=True)
    ap.add_argument("-o", "--output-folder", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-proc", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--top-k", type=int, default=100, help="documents kept per query for retrieval/swap predictions (0 = all)")
    a = ap.parse_args()

    import mteb
    from mteb import ResultCache

    if os.environ.get("HF_URL_MIRROR"):  # clips downloaded once by prefetch_hf_urls.py; no per-clip Hub requests
        import hf_url_mirror
        print(f"URL mirror {os.environ['HF_URL_MIRROR']}: patched {hf_url_mirror.install(os.environ['HF_URL_MIRROR'])} decoders", flush=True)

    scores_collector: list = []
    patch_multilabel_scores(scores_collector)
    out = a.output_folder
    pred_dir = out / "predictions" / slug(a.model)
    pred_dir.mkdir(parents=True, exist_ok=True)

    task = mteb.get_tasks(tasks=[a.task])[0]
    model = mteb.get_model(a.model, device=a.device)
    t0 = time.time()
    res = mteb.evaluate(model, [task], cache=ResultCache(cache_path=out / "results"),
                        encode_kwargs={"batch_size": a.batch_size}, num_proc=a.num_proc,
                        overwrite_strategy="always", prediction_folder=pred_dir)
    if a.top_k:
        for pf in pred_dir.glob(f"{a.task}_predictions.json"):
            truncate_ranked(pf, a.top_k)
    files = [str(p.relative_to(out)) for p in pred_dir.glob(f"{a.task}_*")]
    if scores_collector:
        sp = pred_dir / f"{a.task}_scores.json"
        sp.write_text(json.dumps(scores_collector))
        files.append(str(sp.relative_to(out)))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    main_score = res.task_results[0].get_score() if res.task_results else None
    with (out / "manifest.jsonl").open("a") as f:
        f.write(json.dumps(dict(model=a.model, task=a.task, main_score=main_score, seconds=round(time.time() - t0),
                                mteb_version=mteb.__version__, mteb_commit=commit, batch_size=a.batch_size,
                                files=files, n_score_matrices=len(scores_collector))) + "\n")
    print(f"{a.task} on {a.model}: main score {main_score}; files {files}", flush=True)


if __name__ == "__main__":
    main()
