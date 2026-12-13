"""Pilot: ask a multimodal LLM to do the Cinematic tasks (HUME-style LLM reference).

Zero-shot, no training split: the model sees N frames of a clip and the label set (probes) or the candidate
captions (swap tasks) and answers. Same sampled items for every model. Keys are read from <repo>/.env
(GEMINI_API_KEY, OPENAI_API_KEY) and never printed. Responses are cached in --out, so reruns are free.

    uv run --no-sync python scripts/llm_pilot.py --models gemini-2.5-flash gpt-4.1 --n 50
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PROBES = {  # task -> (kind, question)
    "CameraBenchSteadinessProbe": (
        "single",
        "How steady is the camera in this clip?",
    ),
    "CameraBenchSpeedProbe": (
        "single",
        "At what speed does the camera move in this clip?",
    ),
    "CameraBenchRotationProbe": (
        "multi",
        "Which camera rotations occur in this clip? (pan = turn left/right, tilt = turn up/down, "
        "roll = rotate about the viewing axis; CW/CCW = clockwise/counterclockwise)",
    ),
    "ShotBenchMovementProbe": (
        "single",
        "What is the camera movement of this film clip?",
    ),
    "ShotBenchShotSizeProbe": ("single", "What is the shot size of this film shot?"),
}
SWAPS = ["CameraBenchCaptionSwap"]
FRAMES_NOTE = "These are {n} frames sampled evenly in time order from one video clip."


def load_env() -> None:
    f = ROOT / ".env"
    for line in f.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def frames_b64(video, n: int, side: int = 512) -> list[str]:
    from PIL import Image

    if isinstance(video, Image.Image):  # image tasks: one frame
        im = video.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return [base64.b64encode(buf.getvalue()).decode()]
    total = len(video)
    idx = np.unique(np.linspace(0, total - 1, n).round().astype(int))
    data = video.get_frames_at(idx.tolist()).data  # N, C, H, W uint8
    out = []
    for fr in data:
        im = Image.fromarray(fr.permute(1, 2, 0).numpy())
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        out.append(base64.b64encode(buf.getvalue()).decode())
    return out


def call(model: str, frames: list[str], prompt: str) -> tuple[str, dict]:
    for attempt in range(6):
        try:
            if model.startswith("gemini"):
                parts = [
                    {"inline_data": {"mime_type": "image/jpeg", "data": f}}
                    for f in frames
                ]
                parts.append({"text": prompt})
                r = httpx.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                    headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]},
                    json={
                        "contents": [{"parts": parts}],
                        "generationConfig": {"temperature": 0},
                    },
                    timeout=180,
                )
                r.raise_for_status()
                j = r.json()
                text = "".join(
                    p.get("text", "")
                    for p in j["candidates"][0]["content"].get("parts", [])
                )
                return text, j.get("usageMetadata", {})
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{f}"},
                }
                for f in frames
            ]
            content.append({"type": "text", "text": prompt})
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": content}],
                    # gpt-5/6 models accept the default temperature only
                    **(
                        {}
                        if model.startswith(("gpt-5", "gpt-6"))
                        else {"temperature": 0}
                    ),
                },
                timeout=180,
            )
            r.raise_for_status()
            j = r.json()
            return j["choices"][0]["message"]["content"], j.get("usage", {})
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (429, 500, 502, 503) and attempt < 5:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
    raise RuntimeError("unreachable")


def parse_json(text: str):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else None


def probe_items(task_name: str, n: int, seed: int):
    import mteb

    t = mteb.get_task(task_name)
    t.load_data()
    d = t.dataset
    split = (d["default"] if "default" in d else d)["test"]
    feat = split.features["label"]
    names = feat.names if hasattr(feat, "names") else None
    if names is None:  # CameraBench: ints index the tag family
        from mteb.tasks.classification.eng import _camerabench as cb

        names = {
            "CameraBenchSteadinessProbe": cb.STEADINESS,
            "CameraBenchSpeedProbe": cb.SPEED,
        }.get(task_name)
    if task_name == "CameraBenchRotationProbe":
        from mteb.tasks.classification.eng import _camerabench as cb

        names = cb.ROTATION
    idx = random.Random(seed).sample(range(len(split)), min(n, len(split)))
    items = []
    labels_all = split["label"]  # column access: does not open the clips
    media = "video" if "video" in split.column_names else "image"
    for i in idx:
        lab = labels_all[i]
        gold = (
            list(lab)
            if isinstance(lab, list)
            else (names[lab] if isinstance(lab, int) else lab)
        )
        items.append(
            {
                "id": f"{task_name}:{i}",
                # opened (downloaded) only when the item still needs an answer
                "video": lambda i=i: split[i][media],
                "gold": gold,
            }
        )
    return items, list(names)


def swap_items(task_name: str, n: int, seed: int):
    import mteb

    t = mteb.get_task(task_name)
    t.load_data()
    sp = t.dataset["default"]["test"]
    q, corpus = sp["queries"], sp["corpus"]
    text = {r["id"]: r["text"] for r in corpus}
    idx = random.Random(seed).sample(range(len(q)), min(n, len(q)))
    items = []
    qids, qtexts = q["id"], q["text"]  # column access: does not open the clips
    for i in idx:
        qid = qids[i]
        cands = sp["top_ranked"][qid]
        gold = [c for c in cands if sp["relevant_docs"][qid].get(c, 0) > 0]
        items.append(
            {
                "id": f"{task_name}:{qid}",
                "video": lambda i=i: q[i]["video"],
                "cands": [text[c] for c in cands],
                "gold": [cands.index(g) + 1 for g in gold],
                "question": qtexts[i],
            }
        )
    return items


def run(args) -> None:
    load_env()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    for name, (kind, question) in PROBES.items():
        items, labels = probe_items(name, args.n, args.seed)
        plan.append((name, kind, question, labels, items))
    for name in SWAPS:
        plan.append((name, "swap", None, None, swap_items(name, args.n, args.seed)))
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    done: dict[str, dict] = {m: {} for m in args.models}
    locks = {m: Lock() for m in args.models}
    for m in args.models:
        cache = out / f"{m}.jsonl"
        if cache.exists():
            for line in cache.read_text().splitlines():
                r = json.loads(line)
                done[m][r["id"]] = r

    def prompt_for(kind, question, labels, it, note):
        if kind == "single":
            return (
                f"{note}\n{question}\nOptions: {json.dumps(labels)}\n"
                'Answer with JSON only: {"answer": "<exactly one option>"}'
            )
        if kind == "multi":
            return (
                f"{note}\n{question}\nOptions: {json.dumps(labels)}\n"
                'Answer with JSON only: {"answer": [<every option that applies>]}'
            )
        cands = "\n".join(f"{k + 1}. {c}" for k, c in enumerate(it["cands"]))
        return (
            f"{note}\n{it['question']}\n{cands}\n"
            'Answer with JSON only: {"answer": [<numbers of every correct candidate>]}'
        )

    def work(job):
        name, kind, question, labels, it = job
        todo = [m for m in args.models if it["id"] not in done[m]]
        if not todo:
            return
        frames = frames_b64(
            it["video"](), args.frames
        )  # decoded once, shared by the models
        prompt = prompt_for(
            kind, question, labels, it, FRAMES_NOTE.format(n=len(frames))
        )
        for m in todo:
            text, usage = call(m, frames, prompt)
            rec = {
                "id": it["id"],
                "task": name,
                "kind": kind,
                "gold": it["gold"],
                "raw": text,
                "usage": usage,
            }
            with locks[m]:
                with (out / f"{m}.jsonl").open("a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                done[m][it["id"]] = rec

    jobs = [
        (name, kind, q, labels, it)
        for name, kind, q, labels, items in plan
        for it in items
    ]
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, jobs))  # re-raises the first error
    for m in args.models:
        print(f"{m}: {len(done[m])} responses in {out / f'{m}.jsonl'}")


def score(out: str, models: list[str]) -> None:
    rows = []
    for model in models:
        by_task: dict[str, list[float]] = {}
        gold_by_task: dict[str, list] = {}
        pred_by_task: dict[str, list] = {}
        bad = 0
        for line in (Path(out) / f"{model}.jsonl").read_text().splitlines():
            r = json.loads(line)
            try:
                ans = parse_json(r["raw"])["answer"]
            except Exception:
                bad += 1
                ans = None
            g = r["gold"]
            if r["kind"] == "single":
                s = float(ans == g)
            else:
                gs = set(g)
                ps = set(ans) if isinstance(ans, list) else set()
                tp = len(gs & ps)
                s = 2 * tp / (len(gs) + len(ps)) if (gs or ps) else 1.0  # set F1
                if r["kind"] == "multi":
                    s = float(ps == gs)  # exact match
            by_task.setdefault(r["task"], []).append(s)
            gold_by_task.setdefault(r["task"], []).append(g)
            pred_by_task.setdefault(r["task"], []).append(ans)
        for t, v in by_task.items():
            rows.append((model, t, len(v), float(np.mean(v))))
        print(f"{model}: unparsable answers {bad}")
    print(f"{'model':20s} {'task':32s} {'n':>4s} score")
    for m, t, n, s in rows:
        print(f"{m:20s} {t:32s} {n:4d} {s:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["gemini-2.5-flash", "gpt-4.1"])
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out", default="/private/tmp/claude-501/s/328322726471/scratchpad/llm_pilot"
    )
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    if not a.score_only:
        run(a)
    score(a.out, a.models)
