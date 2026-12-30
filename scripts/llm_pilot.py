"""Pilot: ask a multimodal LLM to do the Cinematic tasks (HUME-style LLM reference).

Zero-shot, no training split: the model sees N frames of a clip and the label set (probes) or the candidate
captions (swap tasks) and answers. Same sampled items for every model. Keys are read from <repo>/.env
(GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY) and never printed. Responses are cached in --out, so reruns are free.

    uv run --no-sync python scripts/llm_pilot.py --models gemini-2.5-flash gpt-4.1 --n 50

Open models (local transformers, one GPU): `--models hf:Qwen/Qwen2.5-Omni-7B` (also hf:Qwen/Qwen2.5-VL-7B-Instruct,
hf:Qwen/Qwen3-VL-8B-Instruct, hf:Qwen/Qwen2-VL-2B-Instruct). Same prompt text and the same sampled frames as the API
models (the JPEGs are decoded back to PIL), passed as separate images (default) or, with --video-input, as one Qwen
`video` input. Greedy decoding (do_sample=False), max_new_tokens=256, bf16, no thinking, no audio (Qwen2.5-Omni: thinker
only, talker disabled). The model is loaded once per process and generation is serialised with a lock (use --workers 1).
Visual token budget: frames are at most 512 px on the longest side (the same JPEGs the API models get) and the processor
is capped at max_pixels = 512*512 per frame (min_pixels = 64*64), i.e. about 180 tokens per 16:9 frame with 28 px
patches (Qwen2-VL, Qwen2.5-VL, Qwen2.5-Omni) and about 144 with 32 px patches (Qwen3-VL), so 64 frames cost roughly
9k to 12k visual tokens as images (about half as video, two frames share a temporal patch). Answers are parsed by the
unchanged `parse_json`; unparsable answers are counted and reported, never repaired. The report at the end of `run`
gives seconds per item and the peak GPU memory (torch.cuda.max_memory_allocated).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import threading
import time
from pathlib import Path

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


def frames_b64(
    video, n: int, side: int = 512, fps: float | None = None, max_frames: int = 64
) -> list[str]:
    from PIL import Image

    if isinstance(video, Image.Image):  # image tasks: one frame
        im = video.convert("RGB")
        im.thumbnail((side, side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=85)
        return [base64.b64encode(buf.getvalue()).decode()]
    total = len(video)
    if fps:  # sample at `fps` frames per second of the clip, at most `max_frames`
        duration = total / float(video.metadata.average_fps)
        n = int(min(max_frames, max(1, round(duration * fps))))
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


def video_bytes_b64(src: dict, side: int = 640) -> tuple[str, float]:
    """The clip as a small mp4 (base64). `src` is a `Video(decode=False)` value: bytes or a path/URL.

    Gemini takes mp4 but not GIF, and the clips are re-encoded so a request stays small.
    """
    import subprocess
    import tempfile

    import httpx

    raw = src.get("bytes")
    path = src.get("path")
    if raw is None and path and path.startswith("http"):
        token = os.environ.get("HF_TOKEN")
        for attempt in range(8):
            try:
                r = httpx.get(
                    path,
                    headers={"Authorization": f"Bearer {token}"} if token else {},
                    follow_redirects=True,
                    timeout=180,
                )
                if r.status_code == 429 and attempt < 7:  # HF quota, resets per window
                    time.sleep(int(r.headers.get("retry-after", 60)) + 5)
                    continue
                r.raise_for_status()
                break
            except httpx.TransportError:
                if attempt == 7:
                    raise
                time.sleep(5)
        raw = r.content
    with tempfile.TemporaryDirectory() as tmp:
        inp, outp = Path(tmp) / "in", Path(tmp) / "out.mp4"
        inp.write_bytes(raw if raw is not None else Path(path).read_bytes())
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(inp), "-an",
                "-vf", f"scale='min({side},iw)':-2,format=yuv420p",
                "-movflags", "+faststart", str(outp),
            ],
            check=True,
        )  # fmt: skip
        dur = float(
            subprocess.run(
                [
                    "ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "default=nw=1:nk=1", str(outp),
                ],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )  # fmt: skip
        return base64.b64encode(outp.read_bytes()).decode(), dur


HF_PREFIX = "hf:"
HF_MAX_NEW_TOKENS = 256
HF_MAX_PIXELS = 512 * 512  # per frame; frames are already <= 512 px on the longest side
HF_MIN_PIXELS = 64 * 64
OMNI_SYSTEM = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
    "auditory and visual inputs, as well as generating text and speech."
)
_HF_MODELS: dict[str, tuple] = {}  # repo -> (processor, model, generator); loaded once per process
_HF_LOCK = threading.Lock()  # the model is not thread safe


def _hf_load(repo: str):
    if repo in _HF_MODELS:
        return _HF_MODELS[repo]
    import torch
    import transformers as tf

    kw = dict(dtype=torch.bfloat16)
    processor = tf.AutoProcessor.from_pretrained(repo)
    if "omni" in repo.lower():
        # thinker only: no talker, no audio output
        cfg = tf.AutoConfig.from_pretrained(repo)
        cfg.enable_audio_output = False
        model = tf.Qwen2_5OmniForConditionalGeneration.from_pretrained(repo, config=cfg, **kw)
        gen = model.thinker
    else:
        model = tf.AutoModelForImageTextToText.from_pretrained(repo, **kw)
        gen = model
    model.to("cuda").eval()
    ip = processor.image_processor
    ip.size = {"shortest_edge": HF_MIN_PIXELS, "longest_edge": HF_MAX_PIXELS}
    vp = getattr(processor, "video_processor", None)
    if vp is not None:
        vp.size = {"shortest_edge": HF_MIN_PIXELS, "longest_edge": HF_MAX_PIXELS}
    _HF_MODELS[repo] = (processor, model, gen)
    return _HF_MODELS[repo]


def call_hf(
    model: str,
    frames: list[str],
    prompt: str,
    video_input: bool = False,
    fps: float | None = None,
) -> tuple[str, dict]:
    import torch
    from PIL import Image

    repo = model.removeprefix(HF_PREFIX)
    imgs = [Image.open(io.BytesIO(base64.b64decode(f))).convert("RGB") for f in frames]
    video_input = video_input and len(imgs) >= 2  # a single image (shot-size tasks) stays an image: Qwen video needs >= 2 frames
    if video_input:
        media = [{"type": "video", "video": imgs}]
    else:
        media = [{"type": "image", "image": im} for im in imgs]
    messages = [{"role": "user", "content": [*media, {"type": "text", "text": prompt}]}]
    if "omni" in repo.lower():
        messages.insert(0, {"role": "system", "content": [{"type": "text", "text": OMNI_SYSTEM}]})
    kwargs = {}
    if video_input:
        kwargs["videos_kwargs"] = {"do_sample_frames": False, **({"fps": fps} if fps else {})}
    with _HF_LOCK:
        processor, _, gen = _hf_load(repo)
        t0 = time.time()
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **kwargs,
        ).to("cuda")
        n_in = int(inputs["input_ids"].shape[1])
        with torch.inference_mode():
            out = gen.generate(
                **inputs,
                max_new_tokens=HF_MAX_NEW_TOKENS,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
            )
        new = out[:, n_in:]
        text = processor.batch_decode(new, skip_special_tokens=True)[0]
        usage = {
            "input_tokens": n_in,
            "output_tokens": int(new.shape[1]),
            "truncated": int(new.shape[1]) >= HF_MAX_NEW_TOKENS,
            "seconds": round(time.time() - t0, 2),
            "n_frames": len(frames),
            "video_input": video_input,
        }
    return text, usage


def call(
    model: str,
    frames: list[str],
    prompt: str,
    video_mp4: str | None = None,
    video_fps: float | None = None,
    video_input: bool = False,
) -> tuple[str, dict]:
    if model.startswith(HF_PREFIX):
        return call_hf(model, frames, prompt, video_input, video_fps)
    import httpx

    for attempt in range(6):
        try:
            if model.startswith("gemini"):
                if video_mp4 is not None:
                    part = {"inline_data": {"mime_type": "video/mp4", "data": video_mp4}}
                    if video_fps:
                        part["videoMetadata"] = {"fps": video_fps}
                    parts = [part]
                else:
                    parts = [
                        {"inline_data": {"mime_type": "image/jpeg", "data": f}}
                        for f in frames
                    ]
                parts.append({"text": prompt})
                r = httpx.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model.removesuffix('-video')}:generateContent",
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
            if model.startswith("claude"):
                # Claude has no video input: frames only. Thinking is always on for these models and no
                # sampling parameters are accepted, so reasoning depth is set via effort (medium).
                content = [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": f,
                        },
                    }
                    for f in frames
                ]
                content.append({"type": "text", "text": prompt})
                r = httpx.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={
                        "x-api-key": os.environ["ANTHROPIC_API_KEY"],
                        "anthropic-version": "2023-06-01",
                    },
                    json={
                        "model": model,
                        "max_tokens": 16000,
                        "output_config": {"effort": "medium"},
                        "messages": [{"role": "user", "content": content}],
                    },
                    timeout=600,
                )
                r.raise_for_status()
                j = r.json()
                text = "".join(
                    b.get("text", "") for b in j["content"] if b["type"] == "text"
                )
                return text, {**j.get("usage", {}), "stop_reason": j.get("stop_reason")}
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
            if e.response.status_code in (429, 500, 502, 503, 529) and attempt < 5:
                time.sleep(2 ** (attempt + 1))
                continue
            raise
        except httpx.TransportError:  # dropped connection, timeout
            if attempt < 5:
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
    from datasets import Video

    raw_split = (
        split.cast_column(media, Video(decode=False)) if media == "video" else None
    )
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
                "raw": (lambda i=i: raw_split[i][media])
                if raw_split is not None
                else None,
                "gold": gold,
            }
        )
    return items, list(names)


def swap_items(task_name: str, n: int, seed: int, shuffle_seed: int | None = None):
    import mteb

    t = mteb.get_task(task_name)
    t.load_data()
    sp = t.dataset["default"]["test"]
    q, corpus = sp["queries"], sp["corpus"]
    text = {r["id"]: r["text"] for r in corpus}
    idx = random.Random(seed).sample(range(len(q)), min(n, len(q)))
    items = []
    qids, qtexts = q["id"], q["text"]  # column access: does not open the clips
    from datasets import Video

    raw_q = q.cast_column("video", Video(decode=False))
    for i in idx:
        qid = qids[i]
        cands = list(sp["top_ranked"][qid])
        if shuffle_seed is not None:  # order of the candidates is random per item, reproducible from the seed
            random.Random(f"{shuffle_seed}:{qid}").shuffle(cands)
        gold = [c for c in cands if sp["relevant_docs"][qid].get(c, 0) > 0]
        items.append(
            {
                "id": f"{task_name}:{qid}",
                "video": lambda i=i: q[i]["video"],
                "raw": lambda i=i: raw_q[i]["video"],
                "cands": [text[c] for c in cands],
                "gold": [cands.index(g) + 1 for g in gold],
                "question": qtexts[i],
            }
        )
    return items


def cache_file(out, model: str) -> Path:
    """Response cache for a model; `hf:org/name` becomes `hf-org__name.jsonl` (API model names are unchanged)."""
    return Path(out) / f"{model.replace(':', '-').replace('/', '__')}.jsonl"


def run(args) -> None:
    load_env()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = []
    if not args.swap_only:
        for name, (kind, question) in PROBES.items():
            items, labels = probe_items(name, args.n, args.seed)
            plan.append((name, kind, question, labels, items))
    for name in SWAPS:
        plan.append(
            (name, "swap", None, None, swap_items(name, args.n, args.seed, args.shuffle_cands))
        )
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock

    done: dict[str, dict] = {m: {} for m in args.models}
    locks = {m: Lock() for m in args.models}
    for m in args.models:
        cache = cache_file(out, m)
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
        native = [m for m in todo if m.endswith("-video") and it["raw"] is not None]
        framed = [m for m in todo if m not in native]
        frames, mp4 = [], None
        if framed or not native:
            frames = frames_b64(
                it["video"](), args.frames, fps=args.fps, max_frames=args.max_frames
            )  # decoded once, shared by the frame models
        if native:
            mp4, dur = video_bytes_b64(it["raw"]())
            vfps = min(args.fps, args.max_frames / dur) if args.fps else None
        for m in todo:
            if m in native:
                note = "This is one video clip."
                text, usage = call(
                    m, [], prompt_for(kind, question, labels, it, note), mp4, vfps
                )
            else:
                note = FRAMES_NOTE.format(n=len(frames))
                text, usage = call(
                    m,
                    frames,
                    prompt_for(kind, question, labels, it, note),
                    video_fps=args.fps,
                    video_input=args.video_input,
                )
            rec = {
                "id": it["id"],
                "task": name,
                "kind": kind,
                "gold": it["gold"],
                "raw": text,
                "usage": usage,
            }
            with locks[m]:
                with cache_file(out, m).open("a") as fh:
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
        print(f"{m}: {len(done[m])} responses in {cache_file(out, m)}")
    if any(m.startswith(HF_PREFIX) for m in args.models):
        for m in args.models:
            secs = [r["usage"]["seconds"] for r in done[m].values() if "seconds" in r.get("usage", {})]
            if m.startswith(HF_PREFIX) and secs:
                trunc = sum(bool(r["usage"].get("truncated")) for r in done[m].values())
                print(
                    f"{m}: {np.mean(secs):.1f} s/item over {len(secs)} items, "
                    f"{trunc} answers hit max_new_tokens={HF_MAX_NEW_TOKENS}"
                )
        import torch

        if torch.cuda.is_available():
            print(f"peak GPU memory (max_memory_allocated): {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


def score(out: str, models: list[str]) -> None:
    rows = []
    for model in models:
        by_task: dict[str, list[float]] = {}
        gold_by_task: dict[str, list] = {}
        pred_by_task: dict[str, list] = {}
        bad = 0
        for line in cache_file(out, model).read_text().splitlines():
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
                try:
                    ps = set(ans) if isinstance(ans, list) else set()
                except TypeError:  # elements that are not labels/numbers (e.g. nested lists): invalid answer, not repaired
                    bad += 1
                    ps = set()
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
    ap.add_argument(
        "--fps", type=float, default=None, help="sample at this rate instead of --frames"
    )
    ap.add_argument("--max-frames", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--out", default="/private/tmp/claude-501/s/328322726471/scratchpad/llm_pilot"
    )
    ap.add_argument(
        "--shuffle-cands",
        type=int,
        default=None,
        help="shuffle the order of the caption-swap candidates per item with this seed (gold is remapped)",
    )
    ap.add_argument(
        "--video-input",
        action="store_true",
        help="hf: models only: pass the sampled frames as one Qwen `video` input instead of separate images",
    )
    ap.add_argument("--swap-only", action="store_true", help="run only the caption-swap tasks")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    if not a.score_only:
        run(a)
    score(a.out, a.models)
