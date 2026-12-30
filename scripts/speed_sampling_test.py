"""B1. Does CameraBenchSpeedProbe read clip duration (frame count / timing) instead of camera speed?

Models: facebook/pe-av-small, facebook/pe-av-base, Haon-Chen/e5-omni-7B (all 'variable' frame mode: fps=2, max_frames=64, see
data/model_frame_settings.json, so the number of frames a model sees is min(64, max(1, int(2 * duration)), source frames) and grows with
duration). Task: CameraBenchSpeedProbe (8-shot balanced LogisticRegression, 10 draws, macro recall; mteb defaults).

Conditions (one mteb run each; results go to <out>/<condition>/, never to the main results folder):
  default      model defaults (fps=2, max_frames=64): should reproduce the stored score (sanity check of the environment).
  matched      fixed-sample code path with N per clip = the default frame count of that clip. mteb's fps mode already samples
               uniformly (np.linspace over the clip, modality_collators.FramesCollator.resample_video), so the frame indices are identical
               to 'default' BY CONSTRUCTION; this condition only checks that nothing else in the fps path changes the score. With
               --strip-timing the per-clip video_metadata (fps, duration, frames_indices, which the sentence-transformers wrapper hands to
               e5-omni's Qwen2.5-Omni processor) is replaced by a constant timeline (indices 0..N-1 at 2 fps), so only the frame count
               still carries duration.
  fixed        exactly N frames for every clip (N = --fixed-n, default 11 = int(2 x 5.63 s), the default count of a clip of mean test duration (descriptive stats)),
               which removes the frame-count cue; add --strip-timing to also remove the metadata timeline. Note that the existing frame
               sweep (data/frame_sweep.csv, N in 1..64) already has fixed-N Speed runs for pe-av-small and e5-omni-7B (not pe-av-base).
  durations    CPU only: per clip duration and source frame count (torchcodec metadata, as mteb reads them), plus the default frame count,
               written to <out>/speed_clip_durations.json. Needs the clips (remote GIFs on the Hub, or a local mirror via hf_url_mirror.py).
  duration-baseline  CPU only, after 'durations': same split (source-hash 40/60), same mteb undersampling (_undersample_indices, seed 42,
               8 per label, 10 draws), LogisticRegression(max_iter=100) as mteb, macro recall, on features {duration}, {default frame
               count}, {both}; raw and standardized. Writes data/speed_duration_baseline.json.
  metadata-check  offline: does the task carry an audio column, and can its clips carry an audio stream? Reads only the task definition
               and the cached annotation file (HF hub cache of syCen/CameraBench). Writes data/speed_audio_metadata.json.

Usage:
  python speed_sampling_test.py --dry-run                                  # plan, commands, cost estimate (no imports of mteb models)
  python speed_sampling_test.py --metadata-check                           # offline, safe
  <mteb>/.venv-cinematic-<key>/bin/python speed_sampling_test.py --run default -m facebook/pe-av-small -o RESULTS_DIR
  <mteb>/.venv-cinematic-<key>/bin/python speed_sampling_test.py --run matched -m Haon-Chen/e5-omni-7B -o RESULTS_DIR [--strip-timing]
  <mteb>/.venv-cinematic-<key>/bin/python speed_sampling_test.py --run fixed -m facebook/pe-av-base -o RESULTS_DIR --fixed-n 11
  python speed_sampling_test.py --durations -o RESULTS_DIR                  # CPU, network or mirror
  $MTEB_REPO/.venv/bin/python speed_sampling_test.py --duration-baseline RESULTS_DIR/speed_clip_durations.json
Run --run modes from the mteb checkout (branch feat/cinematic-camera-tasks) with PYTHONPATH=<mteb repo>, as run_frame_sweep.py does.
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from rerun_common import MODELS, MTEB_REPO, eval_seconds  # noqa: E402

TASK = "CameraBenchSpeedProbe"
B1_MODELS = ["facebook/pe-av-small", "facebook/pe-av-base", "Haon-Chen/e5-omni-7B"]
FPS, MAX_FRAMES = 2.0, 64
SEED = 42  # mteb AbsTask default seed (undersampling); the duration baseline uses the same
HF_CACHE = Path.home() / ".cache/huggingface/hub/datasets--syCen--CameraBench/snapshots"


def default_count(duration, n_source):
    return min(min(MAX_FRAMES, max(1, int(duration * FPS))), n_source)


def patch_collator(mode: str, strip_timing: bool, fixed_n: int | None, log: list):
    """Monkeypatch FramesCollator.resample_video (used by both FramesCollator and VideoCollator)."""
    from mteb.models import modality_collators as mc
    orig = mc.FramesCollator.resample_video

    def resample(video, *, fps=None, max_frames=None, num_frames=None, min_frames=1):
        n_src = video.metadata.num_frames
        dur = video.metadata.end_stream_seconds
        if mode == "matched":
            n = default_count(dur, n_src)
            frames, meta = orig(video, num_frames=n)
        elif mode == "fixed":
            frames, meta = orig(video, num_frames=fixed_n)
        else:
            frames, meta = orig(video, fps=fps, max_frames=max_frames, num_frames=num_frames, min_frames=min_frames)
        n = len(meta["frames_indices"])
        log.append({"n_source": n_src, "duration": dur, "n_frames": n, "default_count": default_count(dur, n_src),
                    "indices_equal_default": meta["frames_indices"] == list(mc.frame_indices(n_src, default_count(dur, n_src)))})
        if strip_timing:
            meta = {"fps": FPS, "total_num_frames": n, "duration": n / FPS, "frames_indices": list(range(n))}
        return frames, meta

    mc.FramesCollator.resample_video = staticmethod(resample)


def run(a):
    import mteb
    from mteb import ResultCache
    key, batch = MODELS[a.model]
    cond = a.run + ("-striptiming" if a.strip_timing else "") + (f"-n{a.fixed_n}" if a.run == "fixed" else "")
    out = a.output_folder / cond
    log = []
    if a.run != "default" or a.strip_timing:
        patch_collator(a.run, a.strip_timing, a.fixed_n, log)
    model = mteb.get_model(a.model, device="cuda")  # wrapper defaults: fps=2, max_frames=64 (the patch overrides per clip)
    tasks = mteb.get_tasks(tasks=[TASK])
    print(f"{TASK} on {a.model}: condition {cond}, batch {a.batch_size or batch}, results in {out}", flush=True)
    mteb.evaluate(model, tasks, cache=ResultCache(cache_path=out), encode_kwargs={"batch_size": a.batch_size or batch},
                  overwrite_strategy=a.overwrite_strategy)
    if log:
        (out / f"framelog_{a.model.replace('/', '__')}.json").write_text(json.dumps(log))
        print("clips logged:", len(log), "indices equal to default:", sum(x["indices_equal_default"] for x in log))


def annotations():
    f = sorted(glob.glob(str(HF_CACHE / "*" / "test.jsonl")))
    if not f:
        raise SystemExit(f"no cached test.jsonl under {HF_CACHE}")
    return [json.loads(l) for l in open(f[-1])], f[-1]


def speed_rows():
    """Rebuild the task's split offline, in dataset order, with the task's own helpers (no download)."""
    sys.path.insert(0, MTEB_REPO)
    from mteb.tasks.classification.eng._camerabench import SPEED, in_train, source_id
    rows, path = annotations()
    keep = []
    for r in rows:
        found = [t for t in r["labels"] if t in SPEED]
        if len(found) == 1:
            keep.append({"url": r["Video"], "path": r["path"], "label": SPEED.index(found[0]), "source": source_id(r["path"])})
    for r in keep:
        r["train"] = in_train(r["source"])
    return keep, path, SPEED


def metadata_check(a):
    rows, path = annotations()
    exts = sorted({os.path.splitext(r["Video"])[1] for r in rows})
    src = Path(MTEB_REPO) / "mteb/tasks/classification/eng/camerabench_speed_classification.py"
    txt = src.read_text()
    out = {"script": "speed_sampling_test.py --metadata-check", "seed": None,
           "inputs": [path, str(src), f"{MTEB_REPO}/mteb/tasks/classification/eng/_camerabench.py (probe_splits)",
                      "data/model_frame_settings.json (pe-av note)"],
           "n_annotation_rows": len(rows), "clip_url_extensions": exts,
           "task_input_column_name": "video" if 'input_column_name = "video"' in txt else "see source",
           "task_modalities": "['video']" if 'modalities=["video"]' in txt else "see source",
           "probe_splits_output_columns": ["video", "source_id", "label"],
           "audio_column_in_task_rows": False,
           "audio_stream_possible": not any(e in (".gif",) for e in exts) if exts else None,
           "conclusion": ("The task rows carry only 'video', 'source_id' and 'label' (probe_splits drops everything else) and the task "
                          "modalities are ['video']. The clips are the release's GIF previews (all URLs end in .gif), and GIF cannot hold "
                          "an audio stream. pe-av uses audio only when the batch has an audio column (model_frame_settings.json note; "
                          "PEAudioVisualWrapper reads the separate audio column), so all three models embed video only on this task."),
           "not_checked": "No clip was downloaded or decoded; the statement about audio rests on the file format and the column list."}
    p = ROOT / "data" / "speed_audio_metadata.json"
    if p.exists() and not a.force:
        raise SystemExit(f"{p} exists; pass --force to overwrite this script's own output")
    p.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ["n_annotation_rows", "clip_url_extensions", "audio_column_in_task_rows", "audio_stream_possible"]}))
    print("  ->", p)


def durations(a):
    from torchcodec.decoders import VideoDecoder
    rows, _, _ = speed_rows()
    out = []
    for i, r in enumerate(rows):
        url = r["url"].replace("/resolve/main/", "/resolve/659f73c8899d81ffebd85876e3cdd137435b5e1b/")
        if a.mirror:
            sys.path.insert(0, f"{MTEB_REPO}/scripts")
            from hf_url_mirror import url_to_path
            url = str(Path(a.mirror) / url_to_path(url))
        m = VideoDecoder(url).metadata
        out.append({"path": r["path"], "duration": m.end_stream_seconds, "n_source": m.num_frames,
                    "default_count": default_count(m.end_stream_seconds, m.num_frames)})
        if i % 100 == 0:
            print(i, out[-1], flush=True)
    a.output_folder.mkdir(parents=True, exist_ok=True)
    (a.output_folder / "speed_clip_durations.json").write_text(json.dumps(out))


def duration_baseline(a):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import recall_score
    from sklearn.preprocessing import StandardScaler
    from mteb.tasks.classification.eng.camerabench_speed_classification import CameraBenchSpeedProbe
    rows, path, SPEED = speed_rows()
    dur = {d["path"]: d for d in json.load(open(a.duration_baseline))}
    tr = [r for r in rows if r["train"]]; te = [r for r in rows if not r["train"]]
    task = CameraBenchSpeedProbe()  # only for _undersample_indices / seed / samples_per_label / n_experiments; no data loaded
    task._reset_rng() if hasattr(task, "_reset_rng") else None
    ytr = [r["label"] for r in tr]; yte = np.array([r["label"] for r in te])
    feats = {"duration": lambda r: [dur[r["path"]]["duration"]], "frame_count": lambda r: [dur[r["path"]]["default_count"]],
             "duration+frame_count": lambda r: [dur[r["path"]]["duration"], dur[r["path"]]["default_count"]]}
    sims, idxs = [], None
    for i in range(task.n_experiments):
        idxs, sel = task._undersample_indices(ytr, idxs, experiment_num=i)
        sims.append(list(sel))
    res = {"script": "speed_sampling_test.py --duration-baseline", "seed": task.seed, "samples_per_label": task.samples_per_label,
           "n_experiments": task.n_experiments, "inputs": [path, a.duration_baseline], "n_train_pool": len(tr), "n_test": len(te),
           "classes": SPEED, "results": {}}
    for name, f in feats.items():
        Xtr = np.array([f(r) for r in tr], float); Xte = np.array([f(r) for r in te], float)
        for scaled in (False, True):
            recs = []
            for sel in sims:
                X1, X2 = Xtr[sel], Xte
                if scaled:
                    sc = StandardScaler().fit(X1); X1, X2 = sc.transform(X1), sc.transform(X2)
                clf = LogisticRegression(max_iter=100).fit(X1, np.array(ytr)[sel])
                recs.append(recall_score(yte, clf.predict(X2), average="macro"))
            res["results"][f"{name}{'_scaled' if scaled else ''}"] = {"macro_recall_mean": float(np.mean(recs)) * 100,
                                                                     "sd": float(np.std(recs, ddof=1)) * 100, "per_draw": [100 * x for x in recs]}
            print(name, scaled, round(100 * np.mean(recs), 2))
    p = Path(a.out) if a.out else ROOT / "data" / "speed_duration_baseline.json"
    p.write_text(json.dumps(res, indent=1) + "\n"); print("  ->", p)


def dry_run(a):
    print(__doc__.split("Usage:")[0])
    conds = ["default", "matched", "matched --strip-timing", "fixed --fixed-n 11", "fixed --fixed-n 11 --strip-timing"]
    tot = 0.0
    print("Per-run wall time = stored evaluation_time of the default run (cluster GPU, includes clip download/decoding):")
    for m in B1_MODELS:
        s = eval_seconds(m, TASK); key, b = MODELS[m]
        print(f"  {m:28s} {s/3600 if s else float('nan'):.2f} h per condition  (venv .venv-cinematic-{key}, batch {b})")
        tot += (s or 0) * len(conds)
    save = sum(2 * (eval_seconds(m, TASK) or 0) for m in B1_MODELS if "e5-omni" not in m)
    print(f"Total for {len(conds)} conditions x {len(B1_MODELS)} models: about {tot/3600:.1f} GPU-hours (upper bound). The pe-av wrapper "
          f"does not pass video_metadata to the model, so --strip-timing is a no-op there: skipping those 4 runs leaves {(tot-save)/3600:.1f} h.")
    print("\nCommands (from the mteb repo root, PYTHONPATH=$PWD):")
    for m in B1_MODELS:
        key, _ = MODELS[m]
        for c in conds:
            print(f"  .venv-cinematic-{key}/bin/python {ROOT}/speed_sampling_test.py --run {c} -m {m} -o $RESULTS_DIR/speed-sampling")
    print(f"  python {ROOT}/speed_sampling_test.py --durations -o $RESULTS_DIR/speed-sampling      # CPU, 1,071 GIFs, minutes")
    print(f"  {MTEB_REPO}/.venv/bin/python {ROOT}/speed_sampling_test.py --duration-baseline $RESULTS_DIR/speed-sampling/speed_clip_durations.json")
    print(f"  python {ROOT}/speed_sampling_test.py --metadata-check     # offline")
    print("Nothing was launched (dry run).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--metadata-check", action="store_true")
    g.add_argument("--run", choices=["default", "matched", "fixed"])
    g.add_argument("--durations", action="store_true")
    g.add_argument("--duration-baseline", metavar="DURATIONS_JSON")
    ap.add_argument("-m", "--model", choices=B1_MODELS)
    ap.add_argument("-o", "--output-folder", type=Path)
    ap.add_argument("--strip-timing", action="store_true")
    ap.add_argument("--fixed-n", type=int, default=11)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--overwrite-strategy", default="only-missing")
    ap.add_argument("--mirror", help="local mirror root (hf_url_mirror layout) for --durations")
    ap.add_argument("--out", help="output JSON for --duration-baseline (default data/speed_duration_baseline.json)")
    ap.add_argument("--force", action="store_true", help="overwrite this script's own output file")
    a = ap.parse_args()
    if a.dry_run:
        dry_run(a)
    elif a.metadata_check:
        metadata_check(a)
    elif a.run:
        if not (a.model and a.output_folder):
            ap.error("--run needs -m and -o")
        run(a)
    elif a.durations:
        if not a.output_folder:
            ap.error("--durations needs -o")
        durations(a)
    else:
        duration_baseline(a)


if __name__ == "__main__":
    main()
