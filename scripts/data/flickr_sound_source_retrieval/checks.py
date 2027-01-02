"""Model checks used by create_data.py. Each stage writes WORK/checks/<stage>.json and is skipped when that file exists.

    python checks.py prepare   # CPU: soundtrack and small grey frames of every video
    python checks.py tagger    # AST (AudioSet tagger) on 10-s windows of the full soundtrack
    python checks.py texts     # Qwen3.6-27B reads the uploader text: which source does it say is heard?
    python checks.py windows   # CPU: the 20 s of each video in which the tagger finds the named source best
    python checks.py clips     # Qwen3.6-27B looks at 8 frames of that window
    python checks.py photos    # Qwen3.6-27B looks at the candidate photos
    python checks.py listener  # Audio Flamingo 3 is asked for all sources on all remaining clips

No model used here is scored on the task.
"""

import base64
import io
import json
import os
import subprocess
import sys
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from sources import SOURCES

W = os.environ.get("WORK", "work")
AST = "MIT/ast-finetuned-audioset-10-10-0.4593"
VLM = "Qwen/Qwen3.6-27B"
AF3 = "nvidia/audio-flamingo-3-hf"
CLIP, WINDOW, HOP = 20, 10, 2.5  # seconds
SR = 16000
NAMES = list(SOURCES)
LIST = ", ".join(NAMES)

TEXT_PROMPT = """This is the title, description and tags that a Flickr user wrote for their own video:

"{text}"

For which of these sound sources does the text say, or clearly imply, that the source itself makes a sound that can be heard in the video? {sources}.
Count a source only if a real one is heard. Do not count it when the word is a name, place, band, song, game, toy, costume, dish or figure of speech; when the text only says that the source is seen or present; when the text says it cannot be heard; or when a person imitates it. "stream" must be flowing water. "ship" includes a foghorn. Also say whether the text suggests that the sound was added or edited (soundtrack, music by, slideshow, time-lapse), or is played back from a phone, TV, radio, toy or recording.
Reply as JSON: "reason" (one short sentence), "heard" (list of sources, copied exactly from the list above, may be empty), "added_or_played_back" (true or false)."""

CLIP_PROMPT = """These are {n} frames, in order, from one home video. Reply as JSON:
"reason": one short sentence saying what the video shows.
"still": true if all frames are the same still picture, a slideshow of photos, a screen recording, or animation.
"too_dark": true if the frames are so dark that nothing can be recognised.
"child": true if the face of a real child or teenager is visible clearly enough to recognise that child.
"instrument": true if somebody plays a musical instrument or performs music.
"screen_text": all titles, captions or signs that can be read, as one string, empty if none.
"visible": which of these are visible in at least one frame (real ones, also if small), copied exactly, may be empty: {sources}. For "thunderstorm" lightning must be visible, for "church bell" a bell or a church tower."""

PHOTO_PROMPT = """Look at this photo. Reply as JSON:
"reason": one short sentence saying what the photo shows.
"main_subject": true if {source} is the one clear main subject: easy to recognise, large enough, in focus, and nothing else competes with it.
"real": true if it is an ordinary photo of a real one, not a toy, statue, drawing, logo, screen, sign, museum model or food.
"child": true if the face of a real child or teenager is visible clearly enough to recognise that child.
"names_source": true if readable text in the photo names {source}.
"others": which of these other sound sources are also visible, copied exactly, may be empty: {sources}."""
PHOTO_NAME = {
    "thunderstorm": "lightning",
    "church bell": "a church bell or a bell tower with visible bells",
    "emergency vehicle": "an ambulance, fire engine or police car",
    "stream or waterfall": "a stream or waterfall",
    "sea waves": "breaking sea waves",
    "fireworks": "exploding fireworks",
    "ship": "a ship or ferry",
}

LISTEN_PROMPT = "Listen to the audio carefully. Can you hear {sound}? Answer yes or no."
EXTRA = {
    "_music": "music being played or sung, live or from a recording",
    "_child": "a child speaking or singing",
}


def load(name):
    with open(f"{W}/{name}") as f:
        return json.load(f)


def save(name, x):
    os.makedirs(f"{W}/checks", exist_ok=True)
    with open(f"{W}/checks/{name}.json.part", "w") as f:
        json.dump(x, f, indent=0, ensure_ascii=False)
    os.replace(f"{W}/checks/{name}.json.part", f"{W}/checks/{name}.json")


def ffmpeg(*args):
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2", *map(str, args)],
        capture_output=True,
    )
    # some videos have no soundtrack, create_data.py drops them
    if r.returncode and b"does not contain any stream" not in r.stderr:
        raise RuntimeError(r.stderr.decode())
    return r.stdout


def audio(vid):
    with wave.open(f"{W}/wav/{vid}.wav") as f:
        return (
            np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32)
            / 32768
        )


def prepare():
    """16 kHz mono soundtrack, and grey 64x36 frames at 2 fps (for darkness, still pictures and near-duplicates)."""
    for d in ("wav", "grey"):
        os.makedirs(f"{W}/{d}", exist_ok=True)

    def one(vid):
        raw = f"{W}/raw/{vid}.mp4"
        if not os.path.exists(raw):
            return
        if not os.path.exists(f"{W}/grey/{vid}.npy"):
            ffmpeg(
                "-y",
                "-i",
                raw,
                "-vn",
                "-ac",
                1,
                "-ar",
                SR,
                "-c:a",
                "pcm_s16le",
                f"{W}/wav/{vid}.wav",
            )
            b = ffmpeg(
                "-i",
                raw,
                "-an",
                "-vf",
                "fps=2,scale=64:36",
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "-",
            )
            np.save(
                f"{W}/grey/{vid}.npy",
                np.frombuffer(b[: len(b) // 2304 * 2304], np.uint8).reshape(-1, 36, 64),
            )

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, load("candidates.json")))


def tagger():
    """Per source and window the highest score of its AudioSet classes; also music and the overall top classes."""
    import torch

    torch.set_num_threads(4)
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, fe = (
        ASTForAudioClassification.from_pretrained(AST).to(dev).eval(),
        ASTFeatureExtractor.from_pretrained(AST),
    )
    label = {v: int(k) for k, v in model.config.id2label.items()}
    index = {s: [label[x] for x in v[3].split("|")] for s, v in SOURCES.items()} | {
        "_music": [label["Music"]]
    }
    out = {}
    for vid in load("candidates.json"):
        if not os.path.exists(f"{W}/wav/{vid}.wav"):
            continue
        a = audio(vid)
        if len(a) < SR * 2:
            continue
        starts = np.arange(0, max(len(a) / SR - WINDOW, 0) + HOP, HOP)
        starts = [
            float(t) for t in starts if t == 0 or t + WINDOW <= len(a) / SR + HOP / 2
        ]
        chunks = [a[int(t * SR) : int((t + WINDOW) * SR)] for t in starts]
        p = []
        with torch.no_grad():
            for i in range(0, len(chunks), 32):
                x = fe(chunks[i : i + 32], sampling_rate=SR, return_tensors="pt").to(
                    dev
                )
                p.append(torch.sigmoid(model(**x).logits).cpu().numpy())
        p = np.concatenate(p)
        top = p.max(0).argsort()[::-1][:8]
        out[vid] = {
            "seconds": len(a) / SR,
            "starts": starts,
            "rms_db": float(20 * np.log10(np.sqrt((a**2).mean()) + 1e-9)),
            "score": {
                s: [round(float(x), 4) for x in p[:, ix].max(1)]
                for s, ix in index.items()
            },
            "top": [
                [model.config.id2label[int(i)], round(float(p[:, i].max()), 3)]
                for i in top
            ],
        }
    save("tagger", out)


def ask(llm, prompts, props):
    """prompts: list of (images, text). Greedy, answer constrained to a JSON object with these properties."""
    from vllm import SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    schema = {
        "type": "object",
        "properties": props,
        "required": list(props),
        "additionalProperties": False,
    }
    sp = SamplingParams(
        temperature=0,
        max_tokens=600,
        structured_outputs=StructuredOutputsParams(json=schema),
    )
    msgs = []
    for images, text in prompts:
        c = [
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(b).decode()
                },
            }
            for b in images
        ]
        msgs.append([{"role": "user", "content": [*c, {"type": "text", "text": text}]}])
    out = []
    for o in llm.chat(msgs, sp, chat_template_kwargs={"enable_thinking": False}):
        try:
            out.append(json.loads(o.outputs[0].text))
        except json.JSONDecodeError:
            out.append(None)  # counted and dropped by create_data.py
    return out


T, B = {"type": "string"}, {"type": "boolean"}
S = {"type": "array", "items": {"type": "string", "enum": NAMES}, "maxItems": 8}


def texts(llm):
    cand = load("candidates.json")
    ids = list(cand)
    a = ask(
        llm,
        [([], TEXT_PROMPT.format(text=cand[i]["text"], sources=LIST)) for i in ids],
        {"reason": T, "heard": S, "added_or_played_back": B},
    )
    save("texts", dict(zip(ids, a)))


def windows(llm=None):
    """Start of the clip: highest mean tagger score of the sources that the text names."""
    tag, text, out = load("checks/tagger.json"), load("checks/texts.json"), {}
    for vid, a in text.items():
        if not a or not a["heard"] or vid not in tag:
            continue
        t = tag[vid]
        s = np.mean([t["score"][x] for x in a["heard"]], axis=0)
        inside = lambda b: [
            i
            for i, x in enumerate(t["starts"])
            if b <= x and x + WINDOW <= b + CLIP + HOP / 2
        ]
        starts = [
            b for b in t["starts"] if b == 0 or b + CLIP <= t["seconds"] + HOP / 2
        ]
        best = max(starts, key=lambda b: (round(float(s[inside(b)].mean()), 3), -b))
        ix = inside(best)
        out[vid] = {
            "start": best,
            "seconds": round(min(CLIP, t["seconds"] - best), 2),
            "tagger": {k: max(v[i] for i in ix) for k, v in t["score"].items()},
        }
    save("windows", out)


def clips(llm):
    win, ids = load("checks/windows.json"), []

    def frames(vid):
        w = win[vid]
        out = []
        for k in range(8):
            t = w["start"] + (k + 0.5) * w["seconds"] / 8
            b = ffmpeg(
                "-ss",
                round(t, 2),
                "-i",
                f"{W}/raw/{vid}.mp4",
                "-frames:v",
                1,
                "-vf",
                "scale=512:-2",
                "-q:v",
                4,
                "-f",
                "image2pipe",
                "-c:v",
                "mjpeg",
                "-",
            )
            if b:
                out.append(b)
        return out

    with ThreadPoolExecutor(6) as ex:
        fr = dict(zip(win, ex.map(frames, win)))
    ids = [v for v in win if fr[v]]
    a = ask(
        llm,
        [(fr[v], CLIP_PROMPT.format(n=len(fr[v]), sources=LIST)) for v in ids],
        {
            "reason": T,
            "still": B,
            "too_dark": B,
            "child": B,
            "instrument": B,
            "screen_text": {**T, "maxLength": 400},
            "visible": S,
        },
    )
    save("clips", dict(zip(ids, a)))


def photos(llm):
    from PIL import Image

    cand = load("photo_candidates.json")
    ids = list(cand)
    p = []
    for i in ids:
        s = cand[i]["source"]
        im, buf = Image.open(f"{W}/photos/{i}.jpg").convert("RGB"), io.BytesIO()
        im.thumbnail((768, 768))
        im.save(buf, "JPEG", quality=90)
        p.append(
            (
                [buf.getvalue()],
                PHOTO_PROMPT.format(
                    source=PHOTO_NAME.get(s, "a " + s),
                    sources=", ".join(x for x in NAMES if x != s),
                ),
            )
        )
    a = ask(
        llm,
        p,
        {
            "reason": T,
            "main_subject": B,
            "real": B,
            "child": B,
            "names_source": B,
            "others": S,
        },
    )
    save("photos", dict(zip(ids, a)))


def listener():
    """P(yes) of Audio Flamingo 3 for every source on every clip, from the first answer token."""
    import torch

    torch.set_num_threads(4)
    from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(AF3)
    model = (
        AudioFlamingo3ForConditionalGeneration.from_pretrained(
            AF3, dtype=torch.bfloat16
        )
        .to(dev)
        .eval()
    )
    tok = proc.tokenizer
    tok.padding_side = "left"
    yes, no = (
        [tok.encode(x, add_special_tokens=False)[0] for x in v]
        for v in (("Yes", "yes"), ("No", "no"))
    )
    ask_for = {s: v[4] for s, v in SOURCES.items()} | EXTRA
    win, part = load("checks/windows.json"), f"{W}/checks/listener_part.json"
    out = json.load(open(part)) if os.path.exists(part) else {}
    todo = [v for v in win if v not in out][: int(os.environ.get("LIMIT", 10**6))]
    for n, vid in enumerate(todo):
        w = win[vid]
        a = audio(vid)[int(w["start"] * SR) : int((w["start"] + w["seconds"]) * SR)]
        conv = [
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": a},
                        {"type": "text", "text": LISTEN_PROMPT.format(sound=x)},
                    ],
                }
            ]
            for x in ask_for.values()
        ]
        x = proc.apply_chat_template(
            conv, tokenize=True, add_generation_prompt=True, return_dict=True
        ).to(dev)
        x["input_features"] = x["input_features"].to(torch.bfloat16)
        with torch.no_grad():
            logits = model(**x, logits_to_keep=1).logits[:, -1].float()
        p = torch.softmax(logits, -1)
        y, z = p[:, yes].sum(1), p[:, no].sum(1)
        out[vid] = {s: round(float(q), 4) for s, q in zip(ask_for, y / (y + z))}
        if n == 0:
            print("yes+no mass", (y + z).tolist()[:5], flush=True)
        if n % 100 == 99:
            json.dump(out, open(part, "w"))
    save("listener", out)


if __name__ == "__main__":
    llm = None
    for stage in sys.argv[1:]:
        if stage != "prepare" and os.path.exists(f"{W}/checks/{stage}.json"):
            continue
        if stage in ("texts", "clips", "photos"):
            if llm is None:
                from vllm import LLM

                llm = LLM(
                    model=VLM,
                    max_model_len=16384,
                    limit_mm_per_prompt={"image": 8},
                    gpu_memory_utilization=0.9,
                    seed=0,
                )
            globals()[stage](llm)
        else:
            globals()[stage]()
        print("done", stage, flush=True)
