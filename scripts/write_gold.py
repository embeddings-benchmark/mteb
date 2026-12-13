"""Write gold labels and ids for the Cinematic tasks, in the order mteb scores them (CPU, no model).

  python write_gold.py -o /home/niklas/isaac/predictions-cinematics [-t Task ...]

gold/<Task>.json:
  probes (single and multilabel): {"kind", "label_column", "n_test", "labels": [...per test item in eval order...], "classes": [...],
                                    "ids": [...]| null, "train_size": n}
  retrieval and caption swap:     {"kind": "retrieval", "queries": {qid: text}, "qrels": {qid: {doc_id: grade}}, "n_docs": n}
The probes' test order is the dataset's eval split in order (mteb encodes it unshuffled, no subsampling for these tasks:
checked max_eval_samples is unset). Train subsamples are not stored: mteb draws them with a seed per experiment index.
"""
import argparse, json
from pathlib import Path

import mteb

TASKS = ["CameraBenchSteadinessProbe", "CameraBenchSpeedProbe", "CameraBenchRotationProbe", "CameraBenchTranslationProbe",
         "CameraBenchRotationSingleTagProbe", "CameraBenchTranslationSingleTagProbe", "ShotBenchMovementProbe", "ACaMBenchMovementProbe",
         "VADBTagProbe", "ShotBenchShotSizeProbe", "ShotBenchFramingProbe", "ShotBenchAngleProbe", "ShotBenchLensProbe",
         "ShotBenchCompositionProbe", "FilmShotScaleProbe", "CameraBenchT2VRetrieval", "CameraBenchSameSourceRetrieval",
         "CHAIAspectRetrieval", "CineCapBenchRetrieval", "VriptCameraRetrieval", "ShotFinderStyleColourRetrieval",
         "CameraBenchCaptionSwap", "CHAICaptionSwap"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output-folder", type=Path, required=True)
    ap.add_argument("-t", "--tasks", nargs="*", default=TASKS)
    a = ap.parse_args()
    gold = a.output_folder / "gold"
    gold.mkdir(parents=True, exist_ok=True)
    for name in a.tasks:
        task = mteb.get_task(name)
        task.load_data()
        rec = {"task": name, "type": task.metadata.type, "eval_splits": task.metadata.eval_splits}
        ds_all = task.dataset
        if any(k in ds_all for k in task.metadata.eval_splits):  # {split: data}, no subset level (e.g. ACaM)
            ds_all = {"default": ds_all}
        for sub, splits in ds_all.items():
            for split in task.metadata.eval_splits:
                d = splits[split]
                if hasattr(task, "label_column_name"):
                    labels = list(d[task.label_column_name])
                    feat = d.features[task.label_column_name]
                    names = getattr(feat, "names", None) or getattr(getattr(feat, "feature", None), "names", None)
                    classes = sorted({l for x in labels for l in (x if isinstance(x, list) else [x])}, key=str)
                    rec[f"{sub}/{split}"] = dict(kind="multilabel" if labels and isinstance(labels[0], list) else "single",
                                                  label_column=task.label_column_name, n_test=len(labels), labels=labels, classes=classes, class_names=names,
                                                  ids=list(d["id"]) if "id" in d.column_names else None,
                                                  train_size=len(splits[task.train_split]) if getattr(task, "train_split", None) in splits else None)
                else:  # retrieval-style: mteb keeps queries / qrels / corpus in dicts
                    rec[f"{sub}/{split}"] = dict(kind="retrieval", queries={str(q["id"]): q.get("text") for q in d["queries"]} if "queries" in d else None,
                                                  qrels=d.get("relevant_docs"), n_docs=len(d["corpus"]) if "corpus" in d else None)
        (gold / f"{name}.json").write_text(json.dumps(rec, default=str))
        print("wrote", name, flush=True)


if __name__ == "__main__":
    main()
