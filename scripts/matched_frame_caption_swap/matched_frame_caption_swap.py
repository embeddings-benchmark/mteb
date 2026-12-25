"""Matched-frame-budget caption swap (review Fix 2). DRAFT: nothing has been run.

Question: do the main-table caption-swap scores depend on each model's default frame setting (fps 1 or 2, capped at 64)?
Table 12 shows Qwen3-VL-Embedding-8B on CameraBenchCaptionSwap rising with N, so this re-runs both caption-swap tasks for every
VARIABLE-frame model with the frame budget forced to the same N, and counts how many models clear chance at that N.

Mechanism (same as the frame sweep, investigations/frame_sweep/run_frame_sweep.py, which produced Table 12):
  model = mteb.get_model(name, device="cuda", fps=None, num_frames=N)   # fixed-sample mode: exactly N uniformly spaced frames
  mteb.evaluate(model, [task], cache=ResultCache(<out>/frames-N), encode_kwargs={"batch_size": B}, overwrite_strategy="only-missing")
fps and num_frames cannot both be set (ValueError in mteb), hence fps=None. Clips shorter than N frames repeat frames in place.
ASSUMPTION: get_model(..., num_frames=N) is accepted by every wrapper below as it was for the five swept models; the other eight
(pe-av-base/large, LCO-3B/7B, OmniEmbed, BidirLM, nemotron, GVE-7B) are NOT verified to accept it. Check with one --run first.
Fixed-frame models (xclip x3, ViCLIP, InternVideo2, VideoPrism, Cosmos, ebind, LanguageBind, VLM2Vec, UME-R1-2B/7B, jina-v5 nano/small,
V-JEPA 2) already use one N and are skipped; so are image-only models (Video2ImagesWrapper, default 8 frames) and Qwen2.5-Omni-7B (not
evaluated). Mistral (API) is excluded unless --include-api; gemini and voyage are not in model_frame_settings.json (API, frames unknown).

Usage (python = /Users/isaac/work/mteb/.venv/bin/python; GPU jobs need the per-model cluster venvs, see the slurm script above):
  python matched_frame_caption_swap.py --dry-run [--n 4 8 16]      # list planned (model, task, N) jobs, runs nothing
  python matched_frame_caption_swap.py --run -m MODEL -t TASK -n 8 # one job (what a slurm array element calls); resumable
  python matched_frame_caption_swap.py --summarize [--n 8]         # reads data/matched_frame_caption_swap/, prints + writes summary.json
Results: data/matched_frame_caption_swap/frames-<N>/results/<model>/<rev>/<Task>.json (mteb ResultCache) plus one compact
<model>__<Task>__N<N>.json per job (score, n_queries, timestamp). A job whose compact JSON exists is skipped.
Reuse: CameraBenchCaptionSwap at N in {1,8,16,32,64} for the five swept models is read from investigations/frame_sweep/results
instead of re-run (dry-run marks them REUSE); CHAICaptionSwap was not swept.

Significance test = the one of Sec. 5.1 / D.1 (analysis/section45/audit.py, audit_out.json), not a new one:
  CameraBenchCaptionSwap: z = (score - 0.5) / SE0, SE0 = null_se_analytic (0.01747, 872 queries), two-sided normal p.
  CHAICaptionSwap: z = (score - null_mean) / null_se (nDCG@10 of a random ranking, simulated: 0.4840, SE 0.00591); also vs the random encoder
    (z = (score - random) / (sqrt2 * null_se)), the comparison behind "20 of 29 above the random encoder".
  Holm over the models tested at that N (audit.py holm()), alpha 0.05, two-sided; 'above' means score > reference.
"""
import argparse, glob, json, math, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent  # mteb repo root
# Dedicated results folder (NOT the usual mteb results cache). Override with MFCS_OUTDIR.
OUTDIR = Path(os.environ.get("MFCS_OUTDIR", ROOT / "results_matched_frame_caption_swap"))
SWEEP = Path(os.environ.get("MFCS_SWEEP", HERE / "no_sweep_results"))  # optional: Table 12 sweep results to REUSE; absent on the cluster
SETTINGS = HERE / "model_frame_settings.json"
AUDIT = HERE / "audit_out.json"
TASKS = ["CameraBenchCaptionSwap", "CHAICaptionSwap"]
SWEPT_NS = [1, 8, 16, 32, 64]  # Table 12 grid; CameraBenchCaptionSwap only
SKIP_UNEVALUATED = {"Qwen/Qwen2.5-Omni-7B"}
API = {"mistralai/Mistral-Multimodal-Embed-1B"}
BATCH = {"Qwen/Qwen3-VL-Embedding-2B": 8}  # base batch size at N <= 16 (run_frame_sweep.py MODELS); default 4
E5 = "Haon-Chen/e5-omni-7B"


def variable_models(include_api=False):
    d = json.load(open(SETTINGS))["models"]
    ms = [m for m, v in d.items() if v["mode"] == "variable" and m not in SKIP_UNEVALUATED and (include_api or m not in API)]
    skipped = {m: v["mode"] for m, v in d.items() if v["mode"] != "variable"}
    return sorted(ms), skipped


def short(m): return m.split("/")[-1]


def batch_for(m, n):
    base = BATCH.get(m, 4)
    return max(1, base // (4 if n >= 64 else 2 if n >= 32 else 1))


def job_file(m, t, n): return OUTDIR / f"{m.replace('/', '__')}__{t}__N{n}.json"


def sweep_score(m, t, n):
    """Score (0..1) from the Table 12 sweep, or None."""
    if t != "CameraBenchCaptionSwap" or n not in SWEPT_NS: return None
    for p in glob.glob(str(SWEEP / f"frames-{n}" / "results" / m.replace("/", "__") / "*" / "experiments" / f"num_frames_{n}" / f"{t}.json")):
        return json.load(open(p))["scores"]["test"][0]["main_score"]
    return None


def plan(ns, include_api):
    ms, skipped = variable_models(include_api)
    return [(m, t, n) for m in ms for t in TASKS for n in ns], ms, skipped


def dry_run(ns, include_api):
    jobs, ms, skipped = plan(ns, include_api)
    todo = 0
    for m, t, n in jobs:
        st = "DONE" if job_file(m, t, n).exists() else ("REUSE" if sweep_score(m, t, n) is not None else "RUN")
        todo += st == "RUN"
        print(f"{st}\t{m}\t{t}\tN={n}\tbatch={batch_for(m, n)}")
    print(f"{len(ms)} variable-frame models, {len(jobs)} (model, task, N) cells, {todo} to run", file=sys.stderr)
    print("skipped (not variable): " + ", ".join(f"{short(k)}[{v}]" for k, v in sorted(skipped.items())), file=sys.stderr)


def run_one(m, t, n, batch):
    import mteb, time
    from mteb import ResultCache
    jf = job_file(m, t, n)
    if jf.exists(): print("done already:", jf); return
    mirror = os.environ.get("HF_URL_MIRROR")  # clips prefetched by scripts/prefetch_hf_urls.py; missing ones still come from the Hub
    if mirror and Path(mirror).is_dir():
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import hf_url_mirror
        print(f"URL mirror {mirror}: patched {hf_url_mirror.install(mirror)} decoders", flush=True)
    cache = ResultCache(cache_path=OUTDIR / f"frames-{n}")
    model = mteb.get_model(m, device="cuda", fps=None, num_frames=n)
    print(f"{t} on {m} with exactly {n} frames, batch {batch or batch_for(m, n)}", flush=True)
    res = mteb.evaluate(model, mteb.get_tasks(tasks=[t]), cache=cache, encode_kwargs={"batch_size": batch or batch_for(m, n)},
                        overwrite_strategy="only-missing")
    tr = res[0] if hasattr(res, "__getitem__") else list(res)[0]
    score = tr.scores["test"][0]["main_score"]
    OUTDIR.mkdir(parents=True, exist_ok=True)
    jf.write_text(json.dumps({"model": m, "task": t, "n_frames": n, "main_score": score, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    print("score", score)


# ---- significance (copied logic of section45/audit.py; do not change without changing the paper's test) ----
def holm(p):
    import numpy as np
    p = np.asarray(p); o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0
    for i, j in enumerate(o):
        run = max(run, (k - i) * p[j]); adj[j] = min(1, run)
    return adj


def collect(ns):
    """{task: {n: {model: score01}}} from job JSONs, plus swept CameraBench scores."""
    out = {t: {n: {} for n in ns} for t in TASKS}
    for p in OUTDIR.glob("*__N*.json"):
        d = json.load(open(p))
        if d["n_frames"] in ns: out[d["task"]].setdefault(d["n_frames"], {})[d["model"]] = d["main_score"]
    ms, _ = variable_models(True)
    for m in ms:
        for n in ns:
            s = sweep_score(m, "CameraBenchCaptionSwap", n)
            if s is not None: out["CameraBenchCaptionSwap"][n].setdefault(m, s)
    return out


def summarize(ns):
    import numpy as np
    from scipy import stats
    A = json.load(open(AUDIT))
    se0 = A["swap_camerabench"]["null_se_analytic"]; rnd_cam = A["swap_camerabench"]["random"]
    mu0, sd0, rnd_chai = A["swap_chai"]["null_mean"], A["swap_chai"]["null_se"], A["swap_chai"]["random"]
    ref = {"CameraBenchCaptionSwap": (0.5, se0, rnd_cam), "CHAICaptionSwap": (mu0, sd0, rnd_chai)}
    data = collect(ns); report = {}
    for t in TASKS:
        mu, se, rnd = ref[t]; report[t] = {}
        for n in ns:
            sc = data[t].get(n, {})
            if not sc: continue
            ms = sorted(sc); x = np.array([sc[m] for m in ms])
            p0 = 2 * stats.norm.sf(np.abs((x - mu) / se)); pr = 2 * stats.norm.sf(np.abs((x - rnd) / (math.sqrt(2) * se)))
            h0, hr = holm(p0), holm(pr)
            report[t][n] = {
                "n_models": len(ms),
                "above_chance_holm": int(((h0 < .05) & (x > mu)).sum()), "below_chance_holm": int(((h0 < .05) & (x < mu)).sum()),
                "above_chance_raw": int(((p0 < .05) & (x > mu)).sum()),
                "above_random_encoder_holm": int(((hr < .05) & (x > rnd)).sum()),
                "scores": {m: round(100 * float(s), 2) for m, s in zip(ms, x)},
                "p_holm_vs_chance": {m: float(h) for m, h in zip(ms, h0)}}
    # per-model score vs N
    print(f"{'model':34s} " + " | ".join(f"{t[:9]:>9s} N={n:<3d}" for t in TASKS for n in ns))
    for m in sorted({m for t in TASKS for n in ns for m in data[t].get(n, {})}):
        print(f"{short(m):34s} " + " | ".join(f"{100 * data[t].get(n, {}).get(m, float('nan')):14.1f}" for t in TASKS for n in ns))
    for t in TASKS:
        for n, r in report[t].items():
            print(f"{t} N={n}: {r['n_models']} models; above chance after Holm {r['above_chance_holm']} "
                  f"(raw {r['above_chance_raw']}), below {r['below_chance_holm']}; above random encoder after Holm {r['above_random_encoder_holm']}")
    # e5-omni-7B flag: below chance at every N?
    e5 = {t: {n: report[t][n]["scores"].get(E5) for n in ns if n in report[t]} for t in TASKS}
    print("\ne5-omni-7B:", json.dumps(e5))
    for t in TASKS:
        mu = ref[t][0] * 100; v = [s for s in e5[t].values() if s is not None]
        if v: print(f"  {t}: {'below' if max(v) < mu else 'not always below'} the {mu:.1f} reference at every N run (max {max(v):.1f}); "
                    f"if below throughout, check the left/right (direction) convention before reading it as a model property")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "summary.json").write_text(json.dumps({"ns": ns, "report": report, "e5_omni_7B": e5,
                                                     "test": "section45/audit.py: z vs 0.5 (SE0) / vs CHAI null (sim), Holm over models, alpha .05"}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--run", action="store_true"); ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--n", type=int, nargs="+", default=[8], help="matched frame budgets (default 8)")
    ap.add_argument("-m", "--model"); ap.add_argument("-t", "--task", choices=TASKS); ap.add_argument("-n", "--num-frames", type=int)
    ap.add_argument("--batch-size", type=int); ap.add_argument("--include-api", action="store_true")
    a = ap.parse_args()
    if a.dry_run: dry_run(a.n, a.include_api)
    elif a.run:
        assert a.model and a.task and a.num_frames, "--run needs -m -t -n"
        run_one(a.model, a.task, a.num_frames, a.batch_size)
    elif a.summarize: summarize(a.n)
    else: ap.print_help()


if __name__ == "__main__":
    main()
