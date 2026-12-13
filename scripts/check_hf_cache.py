"""Check which dataset repos (at the pinned revision) of the Cinematic tasks are completely in the local Hub cache.
Offline, no downloads: snapshot_download(local_files_only=True) raises when files are missing. Run with an mteb venv."""
import mteb
from huggingface_hub import snapshot_download

TASKS = ["CameraBenchSteadinessProbe", "CameraBenchSpeedProbe", "CameraBenchRotationProbe", "CameraBenchTranslationProbe",
         "CameraBenchRotationSingleTagProbe", "CameraBenchTranslationSingleTagProbe", "ShotBenchMovementProbe", "ACaMBenchMovementProbe",
         "VADBTagProbe", "CameraBenchT2VRetrieval", "CameraBenchSameSourceRetrieval", "CHAIAspectRetrieval", "CineCapBenchRetrieval",
         "VriptCameraRetrieval", "CameraBenchCaptionSwap", "CHAICaptionSwap", "ShotBenchShotSizeProbe", "ShotBenchFramingProbe",
         "ShotBenchAngleProbe", "ShotBenchLensProbe", "ShotBenchCompositionProbe", "FilmShotScaleProbe", "ShotFinderStyleColourRetrieval"]
for t in mteb.get_tasks(tasks=TASKS):
    ds = t.metadata.dataset
    path, rev = ds["path"], ds.get("revision")
    try:
        p = snapshot_download(path, repo_type="dataset", revision=rev, local_files_only=True)
        n = sum(1 for _ in __import__("pathlib").Path(p).rglob("*"))
        print(f"OK      {t.metadata.name:40s} {path}@{(rev or '')[:8]}  {n} entries", flush=True)
    except Exception as e:
        print(f"MISSING {t.metadata.name:40s} {path}@{(rev or '')[:8]}  {type(e).__name__}", flush=True)
