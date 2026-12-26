"""Checks the final labels with Qwen3-Omni-30B, which was not used to make them.

Asks whether the source is heard in the video and shown in the photo, for 60 random (photo, video) pairs, 60 control
pairs with a source that is not labelled, and every label of every video. Writes check_labels.json.
"""

import io, json, random, wave
import numpy as np, torch
from datasets import load_dataset, Audio, Image as DImage
from PIL import Image
from transformers import AutoProcessor, Qwen3OmniMoeThinkerForConditionalGeneration

from create_data import MIXED_UP
from sources import SOURCES

N = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
D = "mteb/FlickrSoundSourceI2VARetrieval"
part = lambda p: load_dataset(D, p, split="test")
meta = {r["id"]: r for r in part("metadata")}
qrels = [(r["query-id"], r["corpus-id"]) for r in part("qrels")]
ims = {
    r["id"]: r["image"]["bytes"]
    for r in part("queries").cast_column("image", DImage(decode=False))
}
wav = {}
for r in (
    part("corpus")
    .select_columns(["id", "audio"])
    .cast_column("audio", Audio(decode=False))
):
    with wave.open(io.BytesIO(r["audio"]["bytes"])) as f:
        wav[r["id"]] = (
            np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32)
            / 32768
        )

R = random.Random(60)
pairs = R.sample(qrels, 60)
used = sorted({s for m in meta.values() if m["kind"] == "photo" for s in m["sources"]})
control = []
for _, v in pairs:
    ok = [
        s
        for s in used
        if s not in meta[v]["sources"]
        and not any({s, t} in MIXED_UP for t in meta[v]["sources"])
    ]
    control.append((v, R.choice(ok)))

proc = AutoProcessor.from_pretrained(N)
model = Qwen3OmniMoeThinkerForConditionalGeneration.from_pretrained(
    N, dtype=torch.bfloat16, device_map="cuda"
).eval()
yes, no = (
    [proc.tokenizer.encode(x, add_special_tokens=False)[0] for x in v]
    for v in (("Yes", "yes"), ("No", "no"))
)


def p_yes(text, audio=None, image=None):
    kind = "audio" if audio is not None else "image"
    msg = [
        {
            "role": "user",
            "content": [{"type": kind, kind: "x"}, {"type": "text", "text": text}],
        }
    ]
    t = proc.apply_chat_template(msg, add_generation_prompt=True, tokenize=False)
    x = proc(
        text=[t],
        audio=[audio] if audio is not None else None,
        images=[image] if image is not None else None,
        return_tensors="pt",
        padding=True,
    ).to("cuda")
    x = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in x.items()}
    with torch.no_grad():
        p = torch.softmax(model(**x).logits[0, -1].float(), -1)
    y, n = p[yes].sum().item(), p[no].sum().item()
    return round(y / (y + n), 4)


hear = lambda v, s: p_yes(
    f"Is this sound present in the recording: {SOURCES[s][4]}? Answer only Yes or No.",
    audio=wav[v],
)
show = lambda i, s: p_yes(
    f"Does this photo clearly show this: {s}? Answer only Yes or No.",
    image=Image.open(io.BytesIO(ims[i])).convert("RGB"),
)
out = {"model": N, "seed": 60, "pairs": [], "control": [], "labels": []}
for i, v in pairs:
    s = meta[i]["sources"][0]
    out["pairs"].append(
        {"photo": i, "video": v, "source": s, "heard": hear(v, s), "shown": show(i, s)}
    )
for v, s in control:
    out["control"].append({"video": v, "source": s, "heard": hear(v, s)})
for v, m in meta.items():
    if m["kind"] == "video":
        out["labels"] += [
            {"video": v, "source": s, "heard": hear(v, s)} for s in m["sources"]
        ]
json.dump(out, open("check_labels.json", "w"), indent=1)
bad = [p for p in out["pairs"] if p["heard"] < 0.5 or p["shown"] < 0.5]
print(
    "JUDGE wrong pairs",
    len(bad),
    "/ 60; control heard",
    sum(c["heard"] >= 0.5 for c in out["control"]),
    "/ 60; labels not confirmed",
    sum(x["heard"] < 0.5 for x in out["labels"]),
    "/",
    len(out["labels"]),
)
print(json.dumps(bad))
