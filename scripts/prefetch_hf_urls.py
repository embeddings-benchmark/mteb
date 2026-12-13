"""Download every Hub URL that the Cinematic tasks read at encode time into a local mirror (see hf_url_mirror.py).

Loads each task's data, finds the Video/Image columns whose values are https://huggingface.co/datasets/... URLs, and downloads
each one once (8 threads, retry with backoff on 429). Needs network. Run with an mteb venv:
  python scripts/prefetch_hf_urls.py -o $MIRROR [--tasks A B ...] [--dry-run]
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hf_url_mirror import _HF, url_to_path  # noqa: E402

TASKS = ["CameraBenchSteadinessProbe", "CameraBenchRotationProbe", "CameraBenchT2VRetrieval", "CameraBenchSameSourceRetrieval",
         "CameraBenchCaptionSwap", "CHAIAspectRetrieval", "CHAICaptionSwap", "CineCapBenchRetrieval", "ShotBenchMovementProbe",
         "ACaMBenchMovementProbe", "VADBTagProbe", "VriptCameraRetrieval", "ShotBenchShotSizeProbe", "FilmShotScaleProbe",
         "ShotFinderStyleColourRetrieval"]


def collect(obj, out, seen):
    from datasets import Dataset
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, Dataset):
        for name, feat in obj.features.items():
            if type(feat).__name__ in ("Video", "Image"):
                for v in obj.data.column(name).to_pylist():
                    p = v.get("path") if isinstance(v, dict) else v
                    if isinstance(p, str) and _HF.match(p):
                        out.add(p)
    elif isinstance(obj, dict):
        for v in obj.values():
            collect(v, out, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            collect(v, out, seen)
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            collect(v, out, seen)


def fetch(url, dest, token, tries=8):
    if dest.exists():
        return dest.stat().st_size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(dest)
            return dest.stat().st_size
        except Exception as e:  # 429 and transient errors: back off
            time.sleep(min(30 * (k + 1), 300) if "429" in str(e) else 5 * (k + 1))
            last = e
    raise RuntimeError(f"{url}: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--mirror", type=Path, required=True)
    ap.add_argument("--tasks", nargs="*", default=TASKS)
    ap.add_argument("--dry-run", action="store_true", help="only list the URLs")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    import mteb
    urls = {}
    for name in a.tasks:
        t = mteb.get_tasks(tasks=[name])[0]
        t.load_data()
        found = set()
        collect(t.dataset, found, set())
        urls[name] = sorted(found)
        print(f"{name}: {len(found)} URLs", flush=True)
    allu = sorted(set(u for v in urls.values() for u in v))
    print(f"{len(allu)} distinct URLs", flush=True)
    if a.dry_run:
        return
    token = os.environ.get("HF_TOKEN")
    done = tot = 0
    with ThreadPoolExecutor(a.threads) as ex:
        futs = [ex.submit(fetch, u, url_to_path(u, a.mirror), token) for u in allu]
        for f in futs:
            tot += f.result()
            done += 1
            if done % 200 == 0:
                print(f"{done}/{len(allu)} files, {tot / 1e9:.2f} GB", flush=True)
    (a.mirror / "urls.json").write_text(json.dumps(urls))
    print(f"done: {len(allu)} files, {tot / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
