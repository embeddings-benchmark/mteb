"""Build mteb/EPICSoundsA2VReranking and mteb/EPICSoundsV2AReranking.

Every item is a 1-second window inside one EPIC-SOUNDS sound event, cut from the original EPIC-KITCHENS video into a
48 kHz mono WAV and a silent 640x360 30 fps MP4. The A2V dataset uses the WAVs as queries and the MP4s as corpus,
V2A the other way round. The candidates of a query are the clips of all other participants, and the relevant ones
have the same sound class.

SRC must hold clones of
  https://github.com/epic-kitchens/epic-sounds-annotations          @ 57a922f0d352e9429f1ef8a37eee21758dd3a33c
  https://github.com/epic-kitchens/epic-kitchens-100-annotations    @ ea8b40457a400c3fffa1c7f406ef3dc169cc2522
  https://github.com/epic-kitchens/epic-kitchens-download-scripts   (for data/md5.csv)

    python create_data.py --src SRC --work WORK --out OUT

Each step writes its result to WORK and is skipped when that file exists. The download step fetches 415 source
videos (about 1 TB in total, one at a time, deleted after cutting). The results of the frame and spectrogram checks
made by Claude Fable 5.2, a vision-language model (see README.md), are read from the dataset on the Hub.
Needs huggingface_hub, pandas, numpy, pyarrow, soundfile, librosa, torch, torchcodec, transformers, curl and ffmpeg.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

VIDEO_BASES = {  # EPIC-KITCHENS-55 and the EPIC-KITCHENS-100 extension
    55: "https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/",
    100: "https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m/",
}
ANN_SR = 24000  # the EPIC-SOUNDS start_sample / stop_sample refer to 24 kHz
SEED = 20261218

CLIP_S = 1.0
CLIP_FPS = 30
CLIP_FRAMES = 30
CLIP_W, CLIP_H = 640, 360
AUDIO_SR = 48000
CLIP_SAMPLES = 48000
VIDEO_KBPS = 1200
MP4_BYTES = 170000  # every MP4 is padded to this size, so file size says nothing about the class

# The 24 material-collision classes are left out, as are classes that are not a visible hand action.
CLASSES = {
    "water": "water",
    "cut / chop": "cut_chop",
    "rustle": "rustle",
    "scrub / scrape / scour / wipe": "scrub_scrape_wipe",
    "open / close": "open_close",
    "stir / mix / whisk": "stir_mix_whisk",
    "pour": "pour",
}
# The first-pass description of the annotator must name the final class.
AGREE = {
    "water": [
        "tap running",
        "water splash",
        "water drop",
        "water drops",
        "water",
        "tap opening",
        "water flow",
    ],
    "cut / chop": [
        "cut / chop",
        "cutting",
        "chop/cut",
        "cut/chop",
        "cut food",
        "cutting/chopping",
    ],
    "rustle": ["paper rustle", "rustling"],
    "scrub / scrape / scour / wipe": [
        "scrub / scrape / scour / wipe",
        "scrub / scrape",
        "scrub",
    ],
    "open / close": [
        "open / close drawer",
        "open / close",
        "open cupboard",
        "close cupboard",
        "door",
    ],
    "stir / mix / whisk": ["stir / mix / whisk food", "mix food"],
    "pour": ["pour liquid", "pouring food", "pour food"],
}
# The clip must lie inside an EPIC-KITCHENS-100 action that fits the sound class,
# tested on (verb class, noun class, narration).
RUSTLE_NOUNS = {
    "bag",
    "package",
    "foil",
    "paper",
    "wrap",
    "wrap:plastic",
    "towel:kitchen",
}
SCRUB_VERBS = (
    "wipe",
    "scrub",
    "scour",
    "scrape",
    "sponge",
    "lather",
    "soap",
    "dry",
    "towel",
    "rub",
    "brush",
    "sweep",
    "clean",
    "mop",
)
COMPATIBLE = {
    "cut / chop": lambda v, n, narr: v == "cut",
    "open / close": lambda v, n, narr: v in ("open", "close") and n != "tap",
    "stir / mix / whisk": lambda v, n, narr: v == "mix",
    "pour": lambda v, n, narr: v == "pour",
    "water": lambda v, n, narr: (
        n == "tap" or v in ("fill", "soak") or narr.startswith("rinse")
    ),
    "scrub / scrape / scour / wipe": lambda v, n, narr: (
        v in ("scrub", "scrape", "dry", "rub", "brush") or narr.startswith(SCRUB_VERBS)
    ),
    "rustle": lambda v, n, narr: n in RUSTLE_NOUNS,
}
GUARD = 0.10  # s kept free of any other annotated sound on both sides of the clip
CUT_MAX = 8.0  # s: at most this much of an event is cut from the source video
CUT_PAD = 0.30
# At most 6 events per (video, class) are cut: more than the 2 that can be kept per video, so the audio and frame
# checks still leave enough, while bounding the cutting work per downloaded video.
CUTS_PER_VIDEO_CLASS = 6
# Control events are never used; they are drawn only so the seeded draw matches the published build.
CONTROLS_PER_VIDEO_CLASS = 2

MIN_PEAK_ABOVE_CONTEXT_DB = 6.0
MIN_LEVEL_ABOVE_FLOOR_DB = 6.0
MAX_SPEECH_OR_MUSIC = 0.30
MIN_LUMA = 25.0
MAX_FROZEN = 0.5
# Caps spread each class over many videos and kitchens. 2/8 is the stricter of the two settings tried (2/8, 3/10)
# under which six classes still reach MIN_CLASS_CLIPS. Classes are then cut to the size of the smallest one.
VIDEO_CAP, PARTICIPANT_CAP = 2, 8  # clips per (video, class) and (participant, class)
MIN_CLASS_CLIPS = 60  # only `pour` (15 clips) falls below


def run(cmd: list) -> subprocess.CompletedProcess:
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True)


def ffmpeg(*args) -> None:
    r = run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args])
    if r.returncode != 0:
        raise RuntimeError(r.stderr)


def read_verdicts(name: str) -> pd.Series:
    path = hf_hub_download("mteb/EPICSoundsA2VReranking", name, repo_type="dataset")
    return pd.read_csv(path).set_index("annotation_id").verdict


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        elif b > a:
            out.append((a, b))
    return out


def subtract(intervals, cut):
    out = []
    cut = union(cut)
    for a, b in intervals:
        cur = a
        for c, d in cut:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append((cur, c))
            cur = max(cur, d)
        if cur < b:
            out.append((cur, b))
    return out


def intersect(x, y):
    return sorted(
        (max(a, c), min(b, d)) for a, b in x for c, d in y if min(b, d) > max(a, c)
    )


def load_annotations(src: Path):
    sounds = pd.concat(
        [
            pd.read_csv(
                src / f"epic-sounds-annotations/EPIC_Sounds_{split}.csv"
            ).assign(split=split)
            for split in ("train", "validation")
        ],
        ignore_index=True,
    )
    other = pd.read_csv(
        src / "epic-sounds-annotations/sound_events_not_categorised.csv"
    )
    other = other[other.video_id.isin(set(sounds.video_id))].assign(
        **{"class": "__not_categorised__", "split": "not_categorised"}
    )
    all_sounds = pd.concat([sounds, other], ignore_index=True)
    all_sounds["start"] = all_sounds.start_sample / ANN_SR
    all_sounds["stop"] = all_sounds.stop_sample / ANN_SR
    all_sounds["dur"] = all_sounds.stop - all_sounds.start

    ek = src / "epic-kitchens-100-annotations"
    actions = pd.concat(
        [
            pd.read_csv(ek / f"EPIC_100_{split}.csv")
            for split in ("train", "validation")
        ],
        ignore_index=True,
    )
    verbs = pd.read_csv(ek / "EPIC_100_verb_classes.csv").set_index("id")["key"]
    nouns = pd.read_csv(ek / "EPIC_100_noun_classes.csv").set_index("id")["key"]
    actions["s"] = pd.to_timedelta(actions.start_timestamp).dt.total_seconds()
    actions["e"] = pd.to_timedelta(actions.stop_timestamp).dt.total_seconds()
    actions["v"] = actions.verb_class.map(verbs)
    actions["n"] = actions.noun_class.map(nouns)
    return all_sounds, actions


def select_candidates(src: Path) -> pd.DataFrame:
    """Events of the candidate classes with a usable stretch of at least CLIP_S, and which of them to cut."""
    all_sounds, actions = load_annotations(src)
    c = all_sounds[all_sounds["class"].isin(CLASSES)].copy()
    c["label"] = c["class"].map(CLASSES)
    desc = c.description.astype(str).str.lower().str.strip()
    c["agree"] = [d in AGREE[k] for d, k in zip(desc, c["class"])]
    c["dup_interval"] = c.duplicated(
        ["video_id", "start_sample", "stop_sample"], keep=False
    )

    sounds_by_video = dict(list(all_sounds.groupby("video_id")))
    actions_by_video = dict(list(actions.groupby("video_id")))
    rows = []
    for ix, r in c.iterrows():
        g = sounds_by_video[r.video_id]
        o = g[(g.index != ix) & (g.start - GUARD < r.stop) & (r.start < g.stop + GUARD)]
        # parts of the event with no other annotated sound
        free = subtract(
            [(r.start, r.stop)],
            [(x - GUARD, y + GUARD) for x, y in zip(o.start, o.stop)],
        )
        compatible, narrations = [], ""
        a = actions_by_video.get(r.video_id)
        if a is not None:
            m = a[(a.e > r.start) & (a.s < r.stop)]
            ok = np.array(
                [
                    COMPATIBLE[r["class"]](v, n, str(narr))
                    for v, n, narr in zip(m.v, m.n, m.verb)
                ],
                bool,
            )
            compatible = union(zip(m.s[ok], m.e[ok]))
            narrations = "; ".join(m.narration[ok])
        valid = intersect(free, compatible)
        rows.append(
            {
                "free_runs": [[round(x, 4), round(y, 4)] for x, y in free],
                "valid_runs": [[round(x, 4), round(y, 4)] for x, y in valid],
                "max_free": max([y - x for x, y in free], default=0.0),
                "max_valid": max([y - x for x, y in valid], default=0.0),
                "compatible_coverage": sum(
                    min(y, r.stop) - max(x, r.start) for x, y in compatible
                ),
                "visual_compatible_narrations": narrations,
            }
        )
    c = pd.concat([c.reset_index(drop=True), pd.DataFrame(rows)], axis=1)

    eps = 1e-6
    base = c.agree & ~c.dup_interval & (c.dur >= CLIP_S - eps)
    visual = base & (c.max_valid >= CLIP_S - eps)
    # Events with no compatible visual action at all ("control") are not used, but take
    # part in the seeded draw below.
    control = base & (c.max_free >= CLIP_S - eps) & (c.compatible_coverage == 0)
    c["kind"] = np.where(visual, "visual", np.where(control, "control", ""))
    print(
        f"{int(visual.sum())} events with a usable stretch inside a compatible action"
    )

    # the usable stretch is the longest valid run (earliest on ties)
    runs = [
        v if k == "visual" else f if k == "control" else []
        for k, f, v in zip(c.kind, c.free_runs, c.valid_runs)
    ]
    best = [
        max(r, key=lambda t: (round(t[1] - t[0], 4), -t[0])) if r else (np.nan, np.nan)
        for r in runs
    ]
    c["run_start"], c["run_stop"] = zip(*best)

    rng = np.random.default_rng(SEED)
    c["fetch"] = False
    for (_, _, kind), g in c[c.kind != ""].groupby(
        ["video_id", "class", "kind"], sort=True
    ):
        cap = CUTS_PER_VIDEO_CLASS if kind == "visual" else CONTROLS_PER_VIDEO_CLASS
        picked = rng.permutation(sorted(g.annotation_id))[:cap]
        c.loc[c.annotation_id.isin(list(picked)), "fetch"] = True
    return c[c.kind == "visual"].drop(columns=["free_runs", "valid_runs"])


def source_videos(src: Path, candidates: pd.DataFrame) -> pd.DataFrame:
    md5 = pd.read_csv(src / "epic-kitchens-download-scripts/data/md5.csv")
    md5 = md5[
        md5.file_remote_path.str.match(
            r"(videos/(train|test)/P\d+|P\d+/videos)/P\d+_\d+\.MP4$"
        )
    ].copy()
    md5["video_id"] = md5.file_remote_path.str.extract(r"(P\d+_\d+)\.MP4", expand=False)
    md5["url"] = [
        VIDEO_BASES[int(v)] + p for v, p in zip(md5.version, md5.file_remote_path)
    ]
    videos = sorted(candidates[candidates.fetch].video_id.unique())
    return md5.set_index("video_id").loc[videos, ["url", "md5"]].reset_index()


def cut_span(r):
    """The central CUT_MAX seconds of the usable stretch, and the padded span cut from the video."""
    a, b = float(r.run_start), float(r.run_stop)
    if b - a > CUT_MAX:
        mid = (a + b) / 2
        a, b = mid - CUT_MAX / 2, mid + CUT_MAX / 2
    return a, b, max(0.0, a - CUT_PAD), b + CUT_PAD


def db(p):
    return 10 * np.log10(np.asarray(p, dtype=np.float64) + 1e-12)


def frame_power(x, sr):
    """Mean power of consecutive 100 ms frames."""
    h = int(round(0.1 * sr))
    n = len(x) // h
    return (x[: n * h].reshape(n, h) ** 2).mean(1) if n else np.zeros(0)


class Recording:
    """Full audio of one source video, for placing and measuring clip windows."""

    def __init__(self, flac: Path):
        import soundfile as sf

        self.x32, self.sr = sf.read(flac, dtype="float32")
        self.x = self.x32.astype(np.float64)
        self.cumsum = np.concatenate([[0.0], np.cumsum(self.x**2)])
        self.floor_db = float(db(np.percentile(frame_power(self.x, self.sr), 10)))

    def loudest_window(self, a, b):
        """Start sample of the loudest CLIP_S window inside [a, b] seconds, on a 10 ms grid."""
        sr, n = self.sr, CLIP_SAMPLES
        first, last = int(np.ceil(a * sr - 1e-6)), int(np.floor(b * sr + 1e-6))
        starts = np.arange(first, last - n + 1, int(round(0.01 * sr)))
        starts = starts[starts + n <= len(self.x)]
        if len(starts) == 0:
            return None
        return int(starts[np.argmax(self.cumsum[starts + n] - self.cumsum[starts])])

    def levels(self, s0, event_start, event_stop):
        """Level of the window against the 5 s around the event and against the noise floor of the recording."""
        x, sr = self.x, self.sr
        w = x[s0 : s0 + CLIP_SAMPLES]
        ea, eb = int(event_start * sr), int(event_stop * sr)
        before = x[max(0, ea - 5 * sr) : max(0, ea - sr // 4)]
        after = x[eb + sr // 4 : eb + 5 * sr]
        context = frame_power(np.concatenate([before, after]), sr)
        context_db = float(db(np.median(context))) if len(context) >= 10 else np.nan
        return {
            "peak_above_ctx_db": float(db(frame_power(w, sr).max())) - context_db,
            "rms_above_floor_db": float(db((w**2).mean())) - self.floor_db,
            "clip_frac": float((np.abs(w) > 0.999).mean()),
            "zero_frac": float((w == 0).mean()),
        }

    def audible(self, r):
        s0 = self.loudest_window(*cut_span(r)[:2])
        if s0 is None:
            return False
        m = self.levels(s0, r.start, r.stop)
        return bool(
            m["peak_above_ctx_db"] >= MIN_PEAK_ABOVE_CONTEXT_DB
            and m["rms_above_floor_db"] >= MIN_LEVEL_ABOVE_FLOOR_DB
        )


def audible_extras(video_id, candidates, rec):
    """Further candidates of the video, in seeded order, until a class has CUTS_PER_VIDEO_CLASS audible cuts."""
    picked = candidates[candidates.fetch]
    rest = candidates[~candidates.fetch]
    rng = np.random.default_rng([SEED, int(video_id[1:3]), int(video_id.split("_")[1])])
    extra = []
    for cls, g in rest.groupby("class", sort=True):
        have = sum(rec.audible(r) for _, r in picked[picked["class"] == cls].iterrows())
        g = g.set_index("annotation_id", drop=False)
        for aid in rng.permutation(sorted(g.index)):
            if have >= CUTS_PER_VIDEO_CLASS:
                break
            if rec.audible(g.loc[aid]):
                extra.append(aid)
                have += 1
    return rest[rest.annotation_id.isin(extra)]


def fetch_video(v, candidates: pd.DataFrame, work: Path) -> None:
    """Download one source video, extract its audio and cut the stretch of every selected event."""
    log = work / "fetch_logs" / f"{v.video_id}.json"
    raw = work / "raw" / f"{v.video_id}.MP4"
    for _ in range(3):
        run(["curl", "-sSfL", "--retry", "10", "-C", "-", "-o", raw, v.url])
        if raw.exists() and md5sum(raw) == v.md5:
            break
        raw.unlink(missing_ok=True)
    else:
        raise RuntimeError(f"download of {v.url} failed")
    probe = run(
        ["ffprobe", "-v", "error", "-of", "json", "-show_entries", "stream", raw]
    )
    # mono 48 kHz audio of the whole video; sample 0 is container time 0
    flac = work / "full_audio" / f"{v.video_id}.flac"
    args = "-vn -map 0:a:0 -af aresample=async=1:first_pts=0 -ac 1 -ar 48000"
    ffmpeg("-i", raw, *args.split(), "-c:a", "flac", "-sample_fmt", "s16", flac)

    mine = candidates[candidates.video_id == v.video_id]
    todo = pd.concat(
        [mine[mine.fetch], audible_extras(v.video_id, mine, Recording(flac))]
    )
    clips = []
    for _, c in todo.iterrows():
        _, _, t0, t1 = cut_span(c)
        out = work / "cuts" / f"{c.annotation_id}.mp4"
        # near-lossless 640x360 intermediate at the source frame timing
        args = "-an -sn -dn -map 0:v:0 -vf scale=640:360:flags=lanczos -c:v libx264"
        args += " -preset fast -crf 10 -pix_fmt yuv420p -map_metadata -1 -threads 4"
        ffmpeg(
            "-ss", f"{t0:.6f}", "-i", raw, "-t", f"{t1 - t0:.6f}", *args.split(), out
        )
        clips.append({"annotation_id": c.annotation_id, "t0": t0, "t1": t1})
    streams = json.loads(probe.stdout)["streams"]
    log.write_text(
        json.dumps({"video_id": v.video_id, "streams": streams, "clips": clips})
    )
    raw.unlink()
    print(f"{v.video_id}: {len(clips)} cuts")


def encode_clip(cut: Path, rel: float, out: Path) -> None:
    """CLIP_FRAMES frames from time rel of the cut, at a constant bit rate, padded to MP4_BYTES.

    The bit rate is lowered in steps until the file fits.
    """
    tmp = out.with_name(f".tmp_{out.name}")
    select = f"trim=start={rel - 0.05:.6f}:end={rel + CLIP_S + 0.2:.6f},"
    select += f"setpts=PTS-({rel:.6f}/TB),fps={CLIP_FPS}:start_time=0:round=near"
    for kbps in (1200, 1128, 1056, 960):
        args = f"-frames:v {CLIP_FRAMES} -an -sn -dn -c:v libx264 -preset slow -profile:v high"
        args += f" -b:v {kbps}k -minrate {kbps}k -maxrate {kbps}k -bufsize {kbps // 2}k"
        args += f" -x264-params nal-hrd=cbr:force-cfr=1:keyint={CLIP_FRAMES}:scenecut=0"
        args += " -threads 1 -pix_fmt yuv420p -video_track_timescale 15360"
        args += " -movflags +faststart -map_metadata -1 -fflags +bitexact -flags:v +bitexact"
        ffmpeg("-copyts", "-i", cut, "-vf", select, *args.split(), tmp)
        pad = MP4_BYTES - tmp.stat().st_size
        if pad >= 8:  # filled with an ISO 'free' box
            with open(tmp, "ab") as f:
                f.write(pad.to_bytes(4, "big") + b"free" + b"\0" * (pad - 8))
            tmp.replace(out)
            return
    raise RuntimeError(f"{out} does not fit in {MP4_BYTES} bytes")


def window_video(job):
    """Place the clip window of every cut event of one video and write its WAV and MP4."""
    import soundfile as sf

    work, log, events = job
    fetched = json.loads(log.read_text())
    streams = {s["codec_type"]: s for s in fetched["streams"]}
    rec = Recording(work / "full_audio" / f"{fetched['video_id']}.flac")
    cuts = {c["annotation_id"]: c for c in fetched["clips"]}
    video, audio = streams["video"], streams["audio"]
    source_ok = (
        int(audio["sample_rate"]) == AUDIO_SR
        and video["width"] * 9 == video["height"] * 16
    )
    rows = []
    for _, c in events.iterrows():
        row = {"annotation_id": c.annotation_id, "ok": False}
        s0 = rec.loudest_window(*cut_span(c)[:2])
        if source_ok and s0 is not None:
            row["win_start"] = s0 / rec.sr
            row.update(rec.levels(s0, c.start, c.stop))
            wav = rec.x32[s0 : s0 + CLIP_SAMPLES]
            sf.write(work / "clips" / f"{c.annotation_id}.wav", wav, rec.sr, "PCM_16")
            encode_clip(
                work / "cuts" / f"{c.annotation_id}.mp4",
                row["win_start"] - cuts[c.annotation_id]["t0"],
                work / "clips" / f"{c.annotation_id}.mp4",
            )
            row["ok"] = True
        rows.append(row)
    return rows


def check_clips(work: Path, ids) -> pd.DataFrame:
    """Decode every clip, check it against the clip specification and measure brightness and frozen frames."""
    import torch
    from torchcodec.decoders import AudioDecoder, VideoDecoder

    rows = []
    for aid in ids:
        mp4, wav = work / "clips" / f"{aid}.mp4", work / "clips" / f"{aid}.wav"
        dec = VideoDecoder(str(mp4))
        m = dec.metadata
        frames = dec[:]
        g = frames[:, :, ::8, ::8].float().mean(1)  # coarse brightness
        d = (g[1:] - g[:-1]).abs().mean((1, 2))
        audio = AudioDecoder(str(wav)).get_all_samples()
        x = audio.data.float()
        ok_video = (
            frames.shape[0] == CLIP_FRAMES
            and (m.width, m.height, m.codec) == (CLIP_W, CLIP_H, "h264")
            and abs(m.average_fps - CLIP_FPS) < 1e-6
            and abs(m.duration_seconds - CLIP_S) < 1e-6
            and mp4.stat().st_size == MP4_BYTES
        )
        ok_audio = (
            audio.sample_rate == AUDIO_SR
            and tuple(x.shape) == (1, CLIP_SAMPLES)
            and bool(torch.isfinite(x).all())
        )
        rows.append(
            {
                "annotation_id": aid,
                "ok_video": ok_video,
                "ok_audio": ok_audio,
                "luma_mean": float(g.mean()),
                "frozen_frac": float((d < 0.05).float().mean()),
                "md5_video": md5sum(mp4),
                "md5_audio": md5sum(wav),
            }
        )
    return pd.DataFrame(rows)


def tag_speech_music(work: Path, ids) -> pd.DataFrame:
    """Highest AudioSet (AST) probability of a speech and of a music label per clip."""
    import librosa
    import soundfile as sf
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    name = "MIT/ast-finetuned-audioset-10-10-0.4593"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    extractor = ASTFeatureExtractor.from_pretrained(name)
    model = ASTForAudioClassification.from_pretrained(name).to(device).eval()
    labels = model.config.id2label
    speech_names = {
        "Speech",
        "Male speech, man speaking",
        "Female speech, woman speaking",
        "Child speech, kid speaking",
        "Conversation",
        "Narration, monologue",
        "Singing",
    }
    music_names = {"Music", "Musical instrument", "Singing", "Television", "Radio"}
    speech = [i for i, n in labels.items() if n in speech_names]
    music = [i for i, n in labels.items() if n in music_names]
    rows = []
    with torch.no_grad():
        for i in range(0, len(ids), 32):
            batch = ids[i : i + 32]
            xs = [
                librosa.resample(
                    sf.read(work / "clips" / f"{a}.wav", dtype="float32")[0],
                    orig_sr=AUDIO_SR,
                    target_sr=16000,
                )
                for a in batch
            ]
            inputs = extractor(xs, sampling_rate=16000, return_tensors="pt").to(device)
            probs = torch.sigmoid(model(**inputs).logits).cpu().numpy()
            rows += [
                {
                    "annotation_id": a,
                    "ast_speech": float(p[speech].max()),
                    "ast_music": float(p[music].max()),
                }
                for a, p in zip(batch, probs)
            ]
    return pd.DataFrame(rows)


def sampling_order(pool: pd.DataFrame, rng) -> list[str]:
    """Clips of one class, round-robin over participants and, inside a participant, over videos."""
    by_participant = {}
    for p, g in pool.groupby("participant_id"):
        videos = {
            v: list(rng.permutation(sorted(gg.annotation_id)))
            for v, gg in g.groupby("video_id")
        }
        order = list(rng.permutation(sorted(videos)))
        seq = []
        while any(videos.values()):
            for v in order:
                if videos[v]:
                    seq.append(videos[v].pop())
        by_participant[p] = seq
    out = []
    while any(by_participant.values()):
        for p in rng.permutation(sorted(by_participant)):
            if by_participant[p]:
                out.append(by_participant[p].pop(0))
    return out


def select_clips(d: pd.DataFrame) -> pd.DataFrame:
    """Apply the automatic rules and the two model checks, then cap and balance the classes."""
    d = d[(d.ok == True) & (d.ok_video == True) & (d.ok_audio == True)]  # noqa: E712
    d = d[~d.md5_video.duplicated() & ~d.md5_audio.duplicated()]
    d = d[
        (d.peak_above_ctx_db >= MIN_PEAK_ABOVE_CONTEXT_DB)
        & (d.rms_above_floor_db >= MIN_LEVEL_ABOVE_FLOOR_DB)
        & (d.clip_frac < 0.01)
        & (d.zero_frac < 0.5)
        & (d.ast_speech < MAX_SPEECH_OR_MUSIC)
        & (d.ast_music < MAX_SPEECH_OR_MUSIC)
        & (d.luma_mean >= MIN_LUMA)
        & (d.frozen_frac < MAX_FROZEN)
    ]
    # Frame check, blind to the label: the labelled action is named, clearly visible, and
    # no second sounding action is in view. Spectrogram check of the clips that pass: the
    # clip is not plainly unusable. Clips were checked in sampling order; clips that were
    # never checked are not used.
    frames = read_verdicts("frame_check_verdicts.csv")
    spectrogram = read_verdicts("spectrogram_check_verdicts.csv")
    kept = set(
        d.annotation_id[
            d.annotation_id.map(frames).eq("keep")
            & d.annotation_id.map(spectrogram).eq("ok")
        ]
    )

    rng = np.random.default_rng(SEED)
    video = dict(zip(d.annotation_id, d.video_id))
    participant = dict(zip(d.annotation_id, d.participant_id))
    selected = {}
    for label in sorted(d.label.unique()):
        per_video, per_participant, out = {}, {}, []
        for a in sampling_order(d[d.label == label], rng):
            v, p = video[a], participant[a]
            if a not in kept or per_video.get(v, 0) >= VIDEO_CAP:
                continue
            if per_participant.get(p, 0) >= PARTICIPANT_CAP:
                continue
            per_video[v] = per_video.get(v, 0) + 1
            per_participant[p] = per_participant.get(p, 0) + 1
            out.append(a)
        if len(out) >= MIN_CLASS_CLIPS:
            selected[label] = out
    n = min(len(v) for v in selected.values())
    if (len(selected), n) != (6, 61):
        raise RuntimeError(
            f"expected 6 classes of 61 clips, got {len(selected)} of {n}"
        )
    ids = {a for v in selected.values() for a in v[:n]}
    return (
        d[d.annotation_id.isin(ids)].sort_values("annotation_id").reset_index(drop=True)
    )


def write_parquet(path: Path, columns: dict, features: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns).replace_schema_metadata(
        {"huggingface": json.dumps({"info": {"features": features}})}
    )
    pq.write_table(table, path, row_group_size=100)


def write_datasets(f: pd.DataFrame, clips: Path, urls: pd.Series, out: Path) -> None:
    import pyarrow as pa

    def media(ext):
        return pa.array(
            [
                {"bytes": (clips / f"{a}.{ext}").read_bytes(), "path": f"{a}.{ext}"}
                for a in ids
            ],
            type=pa.struct([("bytes", pa.binary()), ("path", pa.string())]),
        )

    ids = list(f.annotation_id)
    meta = pd.DataFrame(
        {
            "annotation_id": f.annotation_id,
            "video_id": f.video_id,
            "participant_id": f.participant_id,
            "epic_sounds_split": f.split,
            "epic_sounds_class": f["class"],
            "label": f.label,
            "epic_sounds_first_pass_description": f.description,
            "event_start_s": f.start,
            "event_stop_s": f.stop,
            "clip_start_s": f.win_start,
            "clip_stop_s": f.win_start + CLIP_S,
            "epic_kitchens_100_narrations": f.visual_compatible_narrations,
            "peak_above_surroundings_db": f.peak_above_ctx_db.round(2),
            "level_above_noise_floor_db": f.rms_above_floor_db.round(2),
            "source_video_url": f.video_id.map(urls).values,
        }
    )
    participant = dict(zip(f.annotation_id, f.participant_id))
    label = dict(zip(f.annotation_id, f.label))
    string = {"dtype": "string", "_type": "Value"}
    features = {
        "audio": {"sampling_rate": AUDIO_SR, "_type": "Audio"},
        "video": {"_type": "Video"},
    }
    for name, (q_ext, q_col), (c_ext, c_col) in [
        ("EPICSoundsA2VReranking", ("wav", "audio"), ("mp4", "video")),
        ("EPICSoundsV2AReranking", ("mp4", "video"), ("wav", "audio")),
    ]:
        d = out / name
        write_parquet(
            d / "queries/test-00000-of-00001.parquet",
            {"id": [f"q_{a}" for a in ids], q_col: media(q_ext)},
            {"id": string, q_col: features[q_col]},
        )
        write_parquet(
            d / "corpus/test-00000-of-00001.parquet",
            {"id": [f"c_{a}" for a in ids], c_col: media(c_ext)},
            {"id": string, c_col: features[c_col]},
        )
        qrels = {"query-id": [], "corpus-id": [], "score": []}
        top = {"query-id": [], "corpus-ids": []}
        for q in ids:
            candidates = [c for c in ids if participant[c] != participant[q]]
            top["query-id"].append(f"q_{q}")
            top["corpus-ids"].append([f"c_{c}" for c in candidates])
            for c in candidates:
                if label[c] == label[q]:
                    qrels["query-id"].append(f"q_{q}")
                    qrels["corpus-id"].append(f"c_{c}")
                    qrels["score"].append(1)
        write_parquet(
            d / "qrels/test-00000-of-00001.parquet",
            qrels,
            {
                "query-id": string,
                "corpus-id": string,
                "score": {"dtype": "int64", "_type": "Value"},
            },
        )
        write_parquet(
            d / "top_ranked/test-00000-of-00001.parquet",
            top,
            {"query-id": string, "corpus-ids": {"feature": string, "_type": "List"}},
        )
        m = meta.copy()
        m.insert(0, "corpus_id", [f"c_{a}" for a in ids])
        m.insert(0, "query_id", [f"q_{a}" for a in ids])
        (d / "metadata").mkdir(exist_ok=True)
        m.to_parquet(d / "metadata/test-00000-of-00001.parquet", index=False)
        print(f"{name}: {len(ids)} queries, {len(qrels['score'])} qrels")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src", type=Path, required=True, help="clones of the annotation repositories"
    )
    ap.add_argument("--work", type=Path, required=True, help="intermediate files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    work = args.work
    for d in ("raw", "full_audio", "cuts", "fetch_logs", "clips"):
        (work / d).mkdir(parents=True, exist_ok=True)

    if not (work / "candidates.csv").exists():
        select_candidates(args.src).to_csv(work / "candidates.csv", index=False)
    candidates = pd.read_csv(work / "candidates.csv")
    if not (work / "videos.csv").exists():
        source_videos(args.src, candidates).to_csv(work / "videos.csv", index=False)
    videos = pd.read_csv(work / "videos.csv")
    for v in videos.itertuples():
        if not (work / "fetch_logs" / f"{v.video_id}.json").exists():
            fetch_video(v, candidates, work)

    logs = sorted((work / "fetch_logs").glob("*.json"))
    cut = {
        c["annotation_id"] for log in logs for c in json.loads(log.read_text())["clips"]
    }
    candidates = candidates[candidates.annotation_id.isin(cut)]
    if not (work / "windows.csv").exists():
        jobs = [
            (work, log, candidates[candidates.video_id == log.stem]) for log in logs
        ]
        with multiprocessing.Pool(args.jobs) as pool:
            rows = [r for res in pool.imap_unordered(window_video, jobs) for r in res]
        pd.DataFrame(rows).sort_values("annotation_id").to_csv(
            work / "windows.csv", index=False
        )
    windows = pd.read_csv(work / "windows.csv")
    ids = sorted(windows[windows.ok.astype(bool)].annotation_id)
    if not (work / "qc.csv").exists():
        check_clips(work, ids).to_csv(work / "qc.csv", index=False)
    if not (work / "ast.csv").exists():
        tag_speech_music(work, ids).to_csv(work / "ast.csv", index=False)

    d = (
        candidates.merge(windows, on="annotation_id", how="left")
        .merge(
            pd.read_csv(work / "qc.csv"),
            on="annotation_id",
            how="left",
            suffixes=("", "_qc"),
        )
        .merge(pd.read_csv(work / "ast.csv"), on="annotation_id", how="left")
    )
    d = d.sort_values("annotation_id").reset_index(drop=True)
    final = select_clips(d)
    write_datasets(final, work / "clips", videos.set_index("video_id").url, args.out)


if __name__ == "__main__":
    main()
