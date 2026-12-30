"""Check that saved predictions line up with the gold files: recompute the headline metric from (predictions, gold) and compare it
with the score mteb wrote for the same run.   python align_check.py -o /home/niklas/isaac/predictions-cinematics
Probes (single label): accuracy and macro recall per seed vs scores_per_experiment. Retrieval/swap: nDCG@10 from the saved top-100.
Multilabel: n rows / n classes of the saved matrices vs gold."""
import argparse, glob, json, math
from pathlib import Path
import numpy as np


def load(p):
    return json.loads(Path(p).read_text())


def ndcg10(ranked, rel):
    gains = [rel.get(d, 0) for d in ranked[:10]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("-o", type=Path, required=True); a = ap.parse_args()
    rows = []
    for pf in sorted(glob.glob(str(a.o / "predictions" / "*" / "*_predictions.json"))):
        pf = Path(pf); task = pf.name[: -len("_predictions.json")]; slug = pf.parent.name
        gp = a.o / "gold" / f"{task}.json"
        if not gp.exists(): rows.append((slug, task, "NO GOLD", "")); continue
        gold, pred = load(gp), load(pf)
        rp = glob.glob(str(a.o / "results" / "results" / slug / "*" / f"{task}.json"))
        res = load(rp[0])["scores"] if rp else {}
        for sub, splits in pred.items():
            if sub == "mteb_model_meta": continue
            for split, p in splits.items():
                g = gold.get(f"{sub}/{split}")
                if g is None: rows.append((slug, task, f"{split}: no gold", "")); continue
                r = res.get(split, [{}])[0]
                if g["kind"] == "single":
                    y = np.array(g["labels"]); accs, recs = [], []
                    for yp in p:
                        yp = np.array(yp)
                        if len(yp) != len(y): accs = None; break
                        accs.append((yp == y).mean())
                        recs.append(np.mean([(yp[y == c] == c).mean() for c in np.unique(y)]))
                    if accs is None: rows.append((slug, task, f"{split}: LENGTH {len(p[0])} vs gold {len(y)}", "")); continue
                    exp = r.get("scores_per_experiment", [])
                    da = max(abs(np.array(accs) - np.array([e["accuracy"] for e in exp]))) if exp else float("nan")
                    dr = max(abs(np.array(recs) - np.array([e["recall"] for e in exp]))) if exp else float("nan")
                    ok = da < 1e-6 and dr < 1e-6
                    rows.append((slug, task, f"{split}: single n={len(y)}", f"{'OK' if ok else 'MISMATCH'} max|d acc|={da:.2g} max|d recall|={dr:.2g}"))
                elif g["kind"] == "multilabel":
                    n = len(g["labels"]); shp = (len(p[0]), len(p[0][0]) if p[0] else 0)
                    rows.append((slug, task, f"{split}: multilabel gold n={n}", f"{'OK' if shp[0] == n else 'LENGTH'} saved {shp}, classes {len(g['classes'])}"))
                else:
                    qrels = g["qrels"]; vals = []
                    for qid, docs in p.items():
                        if qid in qrels: vals.append(ndcg10(sorted(docs, key=lambda d: -docs[d]), qrels[qid]))
                    m = float(np.mean(vals)) if vals else float("nan")
                    exp = r.get("ndcg_at_10", float("nan"))
                    rows.append((slug, task, f"{split}: retrieval q={len(p)}/{len(qrels)}", f"{'OK' if abs(m - exp) < 2e-3 else 'MISMATCH'} ndcg10 {m:.4f} vs mteb {exp:.4f}"))
    for r in rows: print(" | ".join(map(str, r)))
    bad = [r for r in rows if "MISMATCH" in r[3] or "LENGTH" in r[2] + r[3] or "NO GOLD" in r[2]]
    print(f"\n{len(rows)} checks, {len(bad)} problems")


if __name__ == "__main__":
    main()
