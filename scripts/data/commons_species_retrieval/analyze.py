"""Content analysis of the transcoded media, read by `create_data.py export`. Needs a GPU.

    python analyze.py --work-dir WORK frames decode audio asr ocr embed

  frames   8 evenly spaced frames per video (ffmpeg) -> media/frames/<sha1>_<k>.jpg
  decode   torchcodec (FFmpeg 4) decodes every frame of every mp4; soundfile reads every wav; PIL opens every jpg
  audio    loudness statistics + AudioSet tags (AST) + voice activity (Silero VAD) for every wav
  asr      Whisper large-v3 transcript of every wav (used to look for spoken species names)
  ocr      EasyOCR on every video frame and every photo (burned-in text)
  embed    DINOv2 (near-duplicates) and SigLIP2 (zero-shot media type) for photos and video frames

Every stage writes cache/an_<stage>.json keyed by "<role>:<sha1>" and skips keys it already has.
"""

import argparse
import glob
import json
import os
import subprocess

import numpy as np

CACHE = MEDIA = None  # set from --work-dir, the same as for create_data.py
NF = 8  # frames per video


def jload(p, default=None):
    return json.load(open(p)) if os.path.exists(p) else default


def jdump(o, p):
    json.dump(o, open(p + ".tmp", "w"), ensure_ascii=False)
    os.replace(p + ".tmp", p)


def items(role, ext):
    return sorted(
        (f"{role}:{os.path.basename(p)[: -len(ext) - 1]}", p)
        for p in glob.glob(f"{MEDIA}/{role}/*.{ext}")
    )


def frame_paths(sha):
    return [f"{MEDIA}/frames/{sha}_{k}.jpg" for k in range(NF)]


def stage_frames():
    os.makedirs(f"{MEDIA}/frames", exist_ok=True)
    tr = jload(f"{CACHE}/transcode.json")
    for key, p in items("video", "mp4"):
        sha = key.split(":")[1]
        if all(os.path.exists(x) for x in frame_paths(sha)):
            continue
        if not tr.get(key, {}).get("ok"):
            continue
        dur = tr[key]["dur"]
        for k, out in enumerate(frame_paths(sha)):
            t = dur * (k + 0.5) / NF
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-nostdin", "-ss", f"{t:.3f}"]
            subprocess.run([*cmd, "-i", p, "-frames:v", "1", "-q:v", "3", out])
    print("frames done", len(glob.glob(f"{MEDIA}/frames/*.jpg")))


def stage_decode():
    import soundfile as sf
    from PIL import Image
    from torchcodec.decoders import VideoDecoder

    out = jload(f"{CACHE}/an_decode.json", {})
    for key, p in items("video", "mp4"):
        if key in out:
            continue
        try:
            d = VideoDecoder(p)
            n = len(d)
            m = d.metadata
            last = None
            for i in range(0, n, 16):  # decode the whole stream in batches
                last = d[i : min(i + 16, n)]
            out[key] = {
                "ok": True,
                "frames": n,
                "h": int(last.shape[-2]),
                "w": int(last.shape[-1]),
                "fps": float(m.average_fps),
                "dur": float(m.duration_seconds),
                "codec": m.codec,
            }
        except Exception as e:
            out[key] = {"ok": False, "err": f"{type(e).__name__}: {str(e)[:200]}"}
    for role in ("audio", "sound"):
        for key, p in items(role, "wav"):
            if key in out:
                continue
            try:
                x, sr = sf.read(p, dtype="float32")
                out[key] = {
                    "ok": bool(
                        sr == 16000
                        and x.ndim == 1
                        and len(x) > 0
                        and np.isfinite(x).all()
                    ),
                    "sr": sr,
                    "samples": len(x),
                }
            except Exception as e:
                out[key] = {"ok": False, "err": f"{type(e).__name__}: {str(e)[:200]}"}
    for key, p in items("image", "jpg"):
        if key in out:
            continue
        try:
            im = Image.open(p)
            im.load()
            out[key] = {
                "ok": im.mode == "RGB" and min(im.size) >= 64,
                "w": im.size[0],
                "h": im.size[1],
                "mode": im.mode,
            }
        except Exception as e:
            out[key] = {"ok": False, "err": f"{type(e).__name__}: {str(e)[:200]}"}
    jdump(out, f"{CACHE}/an_decode.json")
    bad = {k: v for k, v in out.items() if not v["ok"]}
    print("decode checked", len(out), "bad", len(bad), list(bad.items())[:20])


def stage_audio():
    import soundfile as sf
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    name = "MIT/ast-finetuned-audioset-10-10-0.4593"
    fe = ASTFeatureExtractor.from_pretrained(name)
    model = ASTForAudioClassification.from_pretrained(name).cuda().eval()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    vad = load_silero_vad()
    out = jload(f"{CACHE}/an_audio.json", {})
    todo = [
        (k, p)
        for role in ("audio", "sound")
        for k, p in items(role, "wav")
        if k not in out
    ]
    for n, (key, p) in enumerate(todo):
        x, sr = sf.read(p, dtype="float32")
        fr = x[: len(x) // 800 * 800].reshape(-1, 800)  # 50 ms frames
        db = (
            20 * np.log10(np.sqrt((fr**2).mean(1)) + 1e-9)
            if len(fr)
            else np.array([-180.0])
        )
        rec = {
            "rms_db": float(20 * np.log10(np.sqrt((x**2).mean()) + 1e-9)),
            "p95_db": float(np.percentile(db, 95)),
        }
        chunks = [x[i : i + 160000] for i in range(0, len(x), 160000)]
        chunks = [c for c in chunks if len(c) >= 16000] or [x]
        with torch.no_grad():
            inp = fe(chunks, sampling_rate=16000, return_tensors="pt").to("cuda")
            pr = torch.sigmoid(model(**inp).logits).cpu().numpy()
        # mean and max over 10 s chunks
        rec["ast_sel"] = {
            l: [
                round(float(pr.mean(0)[labels.index(l)]), 4),
                round(float(pr.max(0)[labels.index(l)]), 4),
            ]
            for l in (
                "Speech",
                "Narration, monologue",
                "Conversation",
                "Music",
                "Singing",
                "Wind",
                "Wind noise (microphone)",
                "Animal",
                "Bird",
                "Bird vocalization, bird call, bird song",
                "Insect",
                "Frog",
            )
        }
        ts = get_speech_timestamps(
            torch.from_numpy(x), vad, sampling_rate=16000, return_seconds=True
        )
        rec["vad_sec"] = round(sum(t["end"] - t["start"] for t in ts), 2)
        out[key] = rec
        if n % 50 == 0:
            jdump(out, f"{CACHE}/an_audio.json")
            print("audio", n, len(todo), flush=True)
    jdump(out, f"{CACHE}/an_audio.json")
    print("audio done", len(out))


def stage_asr():
    import soundfile as sf
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    name = "openai/whisper-large-v3"
    proc = WhisperProcessor.from_pretrained(name)
    model = (
        WhisperForConditionalGeneration.from_pretrained(name, torch_dtype=torch.float16)
        .cuda()
        .eval()
    )
    out = jload(f"{CACHE}/an_asr.json", {})
    todo = [
        (k, p)
        for role in ("audio", "sound")
        for k, p in items(role, "wav")
        if k not in out
    ]
    for n, (key, p) in enumerate(todo):
        x, sr = sf.read(p, dtype="float32")
        feats = (
            proc(x, sampling_rate=16000, return_tensors="pt")
            .input_features.cuda()
            .half()
        )
        with torch.no_grad():
            lang_ids = model.detect_language(feats)
            ids = model.generate(feats, task="transcribe", max_new_tokens=200)
        out[key] = {
            "lang": proc.tokenizer.decode(lang_ids[0]).strip("<|>"),
            "text": proc.batch_decode(ids, skip_special_tokens=True)[0].strip(),
        }
        if n % 50 == 0:
            jdump(out, f"{CACHE}/an_asr.json")
            print("asr", n, len(todo), flush=True)
    jdump(out, f"{CACHE}/an_asr.json")
    print("asr done", len(out))


def stage_ocr():
    import easyocr

    readers = [
        easyocr.Reader(["en", "de", "nl", "fr", "es"], gpu=True),
        easyocr.Reader(["ru", "en"], gpu=True),
    ]
    out = jload(f"{CACHE}/an_ocr.json", {})
    todo = [(k, [p]) for k, p in items("image", "jpg") if k not in out]
    todo += [
        (k, frame_paths(k.split(":")[1]))
        for k, p in items("video", "mp4")
        if k not in out
    ]
    for n, (key, paths) in enumerate(todo):
        rec = []
        for fi, p in enumerate(paths):
            if not os.path.exists(p):
                continue
            for ri, rd in enumerate(readers):
                for box, text, conf in rd.readtext(p):
                    xs = [pt[0] for pt in box]
                    ys = [pt[1] for pt in box]
                    rec.append(
                        {
                            "f": fi,
                            "r": ri,
                            "t": text,
                            "c": round(float(conf), 3),
                            "box": [
                                int(min(xs)),
                                int(min(ys)),
                                int(max(xs)),
                                int(max(ys)),
                            ],
                        }
                    )
        out[key] = rec
        if n % 50 == 0:
            jdump(out, f"{CACHE}/an_ocr.json")
            print("ocr", n, len(todo), flush=True)
    jdump(out, f"{CACHE}/an_ocr.json")
    print("ocr done", len(out))


ZS = [
    "a photograph of a living animal in the wild",
    "a photograph of a living animal in captivity or held in a hand",
    "a photograph of a living plant, fungus or lichen",
    "a photograph of a dead museum specimen, pinned insect, study skin, skeleton or shell",
    "a drawing, painting, engraving or scientific illustration",
    "a map, chart, diagram or text document",
    "a microscope image",
    "an aquarium or underwater photograph of a living animal",
    "a photograph of people",
    "a landscape photograph without any visible animal",
    "a computer animation or 3D rendering",
    "a title card or slide with text",
]


def stage_embed():
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    dp = AutoProcessor.from_pretrained("facebook/dinov2-base")
    dm = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval()
    sp = AutoProcessor.from_pretrained("google/siglip2-so400m-patch14-384")
    sm = AutoModel.from_pretrained("google/siglip2-so400m-patch14-384").cuda().eval()
    with torch.no_grad():
        tx = sm.get_text_features(
            **sp(text=ZS, padding="max_length", max_length=64, return_tensors="pt").to(
                "cuda"
            )
        )
        tx = getattr(tx, "pooler_output", tx)
        tx = torch.nn.functional.normalize(tx, dim=-1)
    jobs = [(k, [p]) for k, p in items("image", "jpg")] + [
        (k, frame_paths(k.split(":")[1])) for k, p in items("video", "mp4")
    ]
    keys, dino, zs = [], [], {}
    for n, (key, paths) in enumerate(jobs):
        ims = [Image.open(p).convert("RGB") for p in paths if os.path.exists(p)]
        if not ims:
            continue
        with torch.no_grad():
            o = dm(**dp(images=ims, return_tensors="pt").to("cuda"))
            d = torch.nn.functional.normalize(o.last_hidden_state[:, 0], dim=-1)
            e = sm.get_image_features(**sp(images=ims, return_tensors="pt").to("cuda"))
            e = torch.nn.functional.normalize(getattr(e, "pooler_output", e), dim=-1)
            logit = (e @ tx.T) * sm.logit_scale.exp() + sm.logit_bias
        for j in range(len(ims)):
            keys.append(f"{key}:{j}")
            dino.append(d[j].cpu().numpy())
        zs[key] = [
            [round(float(v), 3) for v in row]
            for row in torch.softmax(logit, -1).cpu().numpy()
        ]
        if n % 200 == 0:
            print("embed", n, len(jobs), flush=True)
    np.savez(
        f"{CACHE}/an_embed.npz",
        keys=np.array(keys),
        dino=np.stack(dino).astype("float16"),
    )
    jdump({"labels": ZS, "probs": zs}, f"{CACHE}/an_zeroshot.json")
    print("embed done", len(keys))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stages",
        nargs="+",
        choices=["frames", "decode", "audio", "asr", "ocr", "embed"],
    )
    ap.add_argument("--work-dir", default="work")
    args = ap.parse_args()
    W = os.path.abspath(args.work_dir)
    CACHE, MEDIA = f"{W}/cache", f"{W}/media"
    for st in args.stages:
        globals()["stage_" + st]()
