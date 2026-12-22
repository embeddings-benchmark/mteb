#!/usr/bin/env python3
"""4-Modality Gap & Gap-Closing Intervention Analysis for MOEB Omni-Models (MTEB #5359 & #5360).

Evaluates diverse open omni-embedding models on two
aligned multi-modality benchmarks:
  1. mteb/coco-modality-equivalence (120 MSCOCO items: text, image, audio_human, audio_tts)
  2. mteb/AudioCaps_AV (150 clips: true 4-modality simultaneous text, image [mid-frame],
     audio, video -- decoded via PyAV without torchcodec ABI dependencies)

For every model and dataset, computes:
  - Q1: Pairwise Liang et al. (NeurIPS 2022) centroid cosine distance & unit-sphere L2
        distance between modalities, intra-modal spread, and 5-fold linear probe modality
        separability accuracy.
  - Q2: Exact matched-pool bidirectional retrieval nDCG@10 for all modality pairs
        (giving zero-confound 1:1 matched-pool directional asymmetry A->B - B->A).
  - Q3: Post-hoc gap-closing interventions on retrieval:
        (a) Raw L2-normalized embeddings
        (b) Mean-centering (z_m <- normalize(z_m - mu_m), Liang et al. shift)
        (c) Mean-centering + per-modality variance standardization (z-score)
        comparing cross-modal nDCG@10 and directional asymmetry before vs after closing the gap.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import re
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import av
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, Dataset as HFDataset, Features, Image as HFImage, Value, Video, load_dataset
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from torch.utils.data import DataLoader

import mteb
from mteb._create_dataloaders import _custom_collate_fn, create_dataloader
from mteb.types import PromptType

warnings.filterwarnings("ignore")

DEFAULT_MODELS = [
    "jinaai/jina-embeddings-v5-omni-nano",
    "jinaai/jina-embeddings-v5-omni-small",
    "BidirLM/BidirLM-Omni-2.5B-Embedding",
    "nvidia/omni-embed-nemotron-3b",
    "Haon-Chen/e5-omni-3B",
    "Jazzcharles/AuroLA-Omni-3B",
    "LCO-Embedding/LCO-Embedding-Omni-3B",
    "Tevatron/OmniEmbed-v0.1",
]

COCO_REPO = "mteb/coco-modality-equivalence"
AUDIOCAPS_AV_REPO = "mteb/AudioCaps_AV"
AUDIOCAPS_AV_REV = "5fd062d13a1ea8cdf36923faaacc32c43e6de14e"
TARGET_SR = 16_000


@dataclass
class _PyAVMetadata:
    num_frames: int
    end_stream_seconds: float
    average_fps: float


@dataclass
class _PyAVFrameBatch:
    data: torch.Tensor  # (T, 3, H, W) uint8


class _PyAVVideoDecoder:
    """Drop-in torchcodec.decoders.VideoDecoder shim backed by PyAV.

    Satisfies mteb.models.modality_collators.FramesCollator.resample_video
    (.metadata.num_frames, .metadata.end_stream_seconds, .metadata.average_fps,
    and .get_frames_at(indices).data as (T, 3, H, W) uint8 tensor) without
    loading libtorchcodec.
    """

    def __init__(self, raw_bytes: bytes) -> None:
        self._raw = raw_bytes
        self._frames_rgb: list[np.ndarray] | None = None
        # Probe metadata quickly (and cache downscaled frames if needed)
        container = av.open(io.BytesIO(raw_bytes))
        stream = container.streams.video[0]
        rate = (
            getattr(stream, "average_rate", None)
            or getattr(stream, "guessed_rate", None)
            or getattr(stream, "base_rate", None)
        )
        fps = float(rate) if rate and float(rate) > 0 else 24.0
        n_frames = int(getattr(stream, "frames", 0) or 0)
        s_dur = getattr(stream, "duration", None)
        s_tb = getattr(stream, "time_base", None)
        dur = float(s_dur * s_tb) if s_dur and s_tb else 0.0
        if n_frames <= 0 or dur <= 0.0:
            # Decode once to get exact frame count if container header omits it
            frames = []
            for f in container.decode(video=0):
                frames.append(f.to_ndarray(format="rgb24"))
            n_frames = len(frames)
            if dur <= 0.0:
                dur = n_frames / max(fps, 1.0)
            self._frames_rgb = frames
        container.close()
        self.metadata = _PyAVMetadata(
            num_frames=max(n_frames, 1),
            end_stream_seconds=max(dur, 1.0 / max(fps, 1.0)),
            average_fps=fps,
        )

    def _decode_all(self) -> list[np.ndarray]:
        if self._frames_rgb is not None:
            return self._frames_rgb
        container = av.open(io.BytesIO(self._raw))
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
        container.close()
        if not frames:
            raise RuntimeError("video has no decodable frames")
        # Update exact frame count in case header over-reported
        self.metadata.num_frames = len(frames)
        self._frames_rgb = frames
        return frames

    def middle_pil_image(self) -> Image.Image:
        frames = self._decode_all()
        arr = frames[len(frames) // 2]
        return Image.fromarray(arr).convert("RGB")

    def get_frames_at(self, indices: list[int]) -> _PyAVFrameBatch:
        frames = self._decode_all()
        n = len(frames)
        picked = [frames[min(max(int(i), 0), n - 1)] for i in indices]
        # Stack to (T, H, W, 3) -> transpose to (T, 3, H, W) uint8 matching torchcodec
        arr = np.stack(picked, axis=0)
        tensor = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()
        # Free raw decoded frames immediately after sampling to keep RAM low
        self._frames_rgb = None
        return _PyAVFrameBatch(data=tensor)


def _decode_audio_bytes(raw: bytes, target_sr: int = TARGET_SR) -> dict:
    import torchaudio

    array, sr = sf.read(io.BytesIO(raw))
    if array.ndim > 1:
        array = array.mean(axis=-1)
    array = array.astype(np.float32)
    if sr != target_sr:
        t = torch.from_numpy(array).unsqueeze(0)
        t = torchaudio.functional.resample(t, sr, target_sr)
        array = t.squeeze(0).numpy()
    max_len = target_sr * 15
    if len(array) > max_len:
        array = array[:max_len]
    return {"array": array, "sampling_rate": target_sr, "path": None}


class _SimpleDictDataset:
    def __init__(self, rows: list[dict], features: dict) -> None:
        self._rows = rows
        self.features = features

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict:
        # Return a shallow copy so collators mutating row[...] don't corrupt _rows
        return dict(self._rows[idx])


def _make_audio_loader(ds: Any, batch_size: int) -> DataLoader:
    ds_raw = ds.cast_column("audio", Audio(decode=False))
    rows = []
    for i, r in enumerate(ds_raw):
        aud = r["audio"]
        if isinstance(aud, dict) and aud.get("bytes") is not None:
            dec = _decode_audio_bytes(aud["bytes"])
        elif isinstance(aud, dict) and aud.get("path"):
            with open(aud["path"], "rb") as f:
                dec = _decode_audio_bytes(f.read())
        else:
            arr = np.asarray(aud["array"], dtype=np.float32)
            sr = int(aud["sampling_rate"])
            if arr.ndim > 1:
                arr = arr.mean(axis=-1)
            if sr != TARGET_SR:
                import torchaudio
                arr = torchaudio.functional.resample(torch.from_numpy(arr).unsqueeze(0), sr, TARGET_SR).squeeze(0).numpy()
            dec = {"array": arr[: TARGET_SR * 15], "sampling_rate": TARGET_SR, "path": None}
        rows.append({"audio": dec, "id": str(r.get("id", i))})
    return DataLoader(
        _SimpleDictDataset(rows, {"audio": {}, "id": None}),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_custom_collate_fn,
    )


def _make_video_and_midframe(ds: Any, batch_size: int) -> tuple[DataLoader, list[Image.Image]]:
    ds_raw = ds.cast_column("video", Video(decode=False))
    vid_rows = []
    mid_frames: list[Image.Image] = []
    for i, r in enumerate(ds_raw):
        v = r["video"]
        if isinstance(v, dict) and v.get("bytes") is not None:
            raw_b = v["bytes"]
        elif isinstance(v, dict) and v.get("path"):
            raw_b = Path(v["path"]).read_bytes()
        elif isinstance(v, (str, Path)):
            raw_b = Path(v).read_bytes()
        else:
            raise RuntimeError(f"Unsupported raw video item: {type(v)}")
        dec = _PyAVVideoDecoder(raw_b)
        mid_frames.append(dec.middle_pil_image())
        # Free cached frames before storing decoder in dataset
        dec._frames_rgb = None
        vid_rows.append({"video": dec, "id": str(r.get("id", i))})
    loader = DataLoader(
        _SimpleDictDataset(vid_rows, {"video": {}, "id": None}),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_custom_collate_fn,
    )
    return loader, mid_frames


def _encode(model: Any, loader: DataLoader, task: Any, prompt_type: str, disable_cudnn: bool = False) -> np.ndarray:
    pt = PromptType(prompt_type)
    try:
        with torch.inference_mode(), torch.backends.cudnn.flags(enabled=not disable_cudnn):
            embs = model.encode(
                loader,
                task_metadata=task.metadata,
                hf_split="test",
                hf_subset="default",
                prompt_type=pt,
            )
    except RuntimeError as e:
        if "cudnn" in str(e).lower() and not disable_cudnn:
            print(f"    [WARN] cuDNN error on {prompt_type}; retrying with cudnn disabled...", flush=True)
            with torch.inference_mode(), torch.backends.cudnn.flags(enabled=False):
                embs = model.encode(
                    loader,
                    task_metadata=task.metadata,
                    hf_split="test",
                    hf_subset="default",
                    prompt_type=pt,
                )
        else:
            raise
    if isinstance(embs, torch.Tensor):
        embs = embs.detach().float().cpu().numpy()
    return np.asarray(embs, dtype=np.float32)


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def _centroid_cosine_dist(a: np.ndarray, b: np.ndarray) -> float:
    ma = _l2_norm(a).mean(axis=0)
    mb = _l2_norm(b).mean(axis=0)
    ca = ma / (np.linalg.norm(ma) + 1e-9)
    cb = mb / (np.linalg.norm(mb) + 1e-9)
    return float(1.0 - np.dot(ca, cb))


def _centroid_l2_dist(a: np.ndarray, b: np.ndarray) -> float:
    ma = _l2_norm(a).mean(axis=0)
    mb = _l2_norm(b).mean(axis=0)
    return float(np.linalg.norm(ma - mb))


def _intra_spread(embs: np.ndarray) -> float:
    sub = _l2_norm(embs)
    sims = sub @ sub.T
    mask = ~np.eye(len(sub), dtype=bool)
    return float(1.0 - sims[mask].mean())


def _linear_probe_separability(a: np.ndarray, b: np.ndarray) -> float:
    X = np.vstack([_l2_norm(a), _l2_norm(b)])
    y = np.array([0] * len(a) + [1] * len(b))
    clf = LogisticRegression(max_iter=500, C=1.0, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return float(np.mean(scores))


def _ndcg_at_10_1to1(q_embs: np.ndarray, c_embs: np.ndarray, k: int = 10) -> float:
    """Exact 1-to-1 matched-pool nDCG@k where item i matches item i."""
    q = _l2_norm(q_embs)
    c = _l2_norm(c_embs)
    sims = q @ c.T
    n = len(q)
    scores = []
    for i in range(n):
        ranked = np.argsort(-sims[i])[:k]
        hits = np.where(ranked == i)[0]
        if len(hits) > 0:
            scores.append(1.0 / np.log2(hits[0] + 2.0))
        else:
            scores.append(0.0)
    return float(np.mean(scores))


def _mean_center(embs: np.ndarray) -> np.ndarray:
    u = _l2_norm(embs)
    return _l2_norm(u - u.mean(axis=0, keepdims=True))


def _zscore_center(embs: np.ndarray) -> np.ndarray:
    u = _l2_norm(embs)
    mu = u.mean(axis=0, keepdims=True)
    sd = u.std(axis=0, keepdims=True) + 1e-6
    return _l2_norm((u - mu) / sd)


def analyze_embedding_dict(
    embs_by_mod: dict[str, np.ndarray],
    ids_by_mod: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Compute Q1 geometry, Q2 retrieval + asymmetry, and Q3 gap-closing intervention."""
    mods = list(embs_by_mod.keys())
    if ids_by_mod is not None:
        common = list(ids_by_mod[mods[0]])
        for m in mods[1:]:
            s = set(ids_by_mod[m])
            common = [x for x in common if x in s]
        aligned = {}
        for m in mods:
            idx_map = {x: i for i, x in enumerate(ids_by_mod[m])}
            aligned[m] = np.stack([embs_by_mod[m][idx_map[x]] for x in common])
    else:
        aligned = embs_by_mod
        common = [str(i) for i in range(len(next(iter(aligned.values()))))]

    n_aligned = len(common)
    gap_cos, gap_l2, probe_acc = {}, {}, {}
    spread = {m: round(_intra_spread(aligned[m]), 4) for m in mods}
    retrieval_raw, retrieval_centered, retrieval_zscored = {}, {}, {}
    asymmetry_raw, asymmetry_centered, asymmetry_zscored = {}, {}, {}

    for i, ma in enumerate(mods):
        for mb in mods[i + 1 :]:
            pair = f"{ma}_vs_{mb}"
            gap_cos[pair] = round(_centroid_cosine_dist(aligned[ma], aligned[mb]), 4)
            gap_l2[pair] = round(_centroid_l2_dist(aligned[ma], aligned[mb]), 4)
            probe_acc[pair] = round(_linear_probe_separability(aligned[ma], aligned[mb]), 4)

            ea, eb = aligned[ma], aligned[mb]
            ca, cb = _mean_center(ea), _mean_center(eb)
            za, zb = _zscore_center(ea), _zscore_center(eb)

            ab_raw = _ndcg_at_10_1to1(ea, eb)
            ba_raw = _ndcg_at_10_1to1(eb, ea)
            ab_cen = _ndcg_at_10_1to1(ca, cb)
            ba_cen = _ndcg_at_10_1to1(cb, ca)
            ab_z = _ndcg_at_10_1to1(za, zb)
            ba_z = _ndcg_at_10_1to1(zb, za)

            retrieval_raw[f"{ma}->{mb}"] = round(ab_raw, 4)
            retrieval_raw[f"{mb}->{ma}"] = round(ba_raw, 4)
            retrieval_centered[f"{ma}->{mb}"] = round(ab_cen, 4)
            retrieval_centered[f"{mb}->{ma}"] = round(ba_cen, 4)
            retrieval_zscored[f"{ma}->{mb}"] = round(ab_z, 4)
            retrieval_zscored[f"{mb}->{ma}"] = round(ba_z, 4)

            asymmetry_raw[pair] = round(ab_raw - ba_raw, 4)
            asymmetry_centered[pair] = round(ab_cen - ba_cen, 4)
            asymmetry_zscored[pair] = round(ab_z - ba_z, 4)

    return {
        "n_aligned": n_aligned,
        "dim": int(next(iter(aligned.values())).shape[1]),
        "gap_cosine": gap_cos,
        "gap_l2": gap_l2,
        "linear_probe_acc": probe_acc,
        "intra_spread": spread,
        "retrieval_raw_ndcg10": retrieval_raw,
        "retrieval_mean_centered_ndcg10": retrieval_centered,
        "retrieval_zscored_ndcg10": retrieval_zscored,
        "asymmetry_raw": asymmetry_raw,
        "asymmetry_mean_centered": asymmetry_centered,
        "asymmetry_zscored": asymmetry_zscored,
    }


def eval_coco(model: Any, batch_size: int) -> dict[str, Any]:
    """Encode all 4 COCOModalEquiv modalities (text, image, audio_human, audio_tts)."""
    specs = [
        ("text", "t2i", "queries", "COCOModalEquivT2IRetrieval", "query"),
        ("image", "t2i", "corpus", "COCOModalEquivT2IRetrieval", "document"),
        ("audio_human", "a2i_h", "queries", "COCOModalEquivA2IHumanRetrieval", "query"),
        ("audio_tts", "a2i_s", "queries", "COCOModalEquivA2ITTSRetrieval", "query"),
    ]
    embs, ids = {}, {}
    for mod, cfg, split_type, task_name, ptype in specs:
        ds = load_dataset(COCO_REPO, f"{cfg}-{split_type}", split="test")
        task = mteb.get_task(task_name)
        raw_ids = [re.sub(r"^[a-z]+_", "", str(x)) for x in ds["id"]]
        is_aud = mod.startswith("audio")
        if is_aud:
            loader = _make_audio_loader(ds, batch_size)
        else:
            loader = create_dataloader(ds, task_metadata=task.metadata, prompt_type=ptype, batch_size=batch_size)
        t0 = time.time()
        e = _encode(model, loader, task, ptype, disable_cudnn=is_aud)
        print(f"    [COCO] {mod:12s} shape={e.shape} ({time.time()-t0:.1f}s)", flush=True)
        embs[mod] = e
        ids[mod] = raw_ids
    return analyze_embedding_dict(embs, ids)


def eval_audiocaps_av(model: Any, batch_size: int, max_items: int = 150) -> dict[str, Any]:
    """True 4-modality evaluation on AudioCaps_AV: text, image (mid-frame), audio, video."""
    ds_full = load_dataset(
        AUDIOCAPS_AV_REPO,
        revision=AUDIOCAPS_AV_REV,
        data_files={"test": "data/test-00000-of-00003.parquet"},
        split="test",
    )
    n = min(max_items, len(ds_full))
    ds = ds_full.select(range(n))
    ds = ds.add_column("id", [str(i) for i in range(n)])

    t_v2t = mteb.get_task("AudioCapsAVV2TRetrieval")
    t_a2v = mteb.get_task("AudioCapsAVA2VRetrieval")
    t_i2t = mteb.get_task("COCOModalEquivI2TRetrieval")

    embs: dict[str, np.ndarray] = {}

    # 1. Text
    ds_text = ds.select_columns(["id", "caption"]).rename_column("caption", "text")
    loader_t = create_dataloader(ds_text, task_metadata=t_v2t.metadata, prompt_type="document", batch_size=batch_size)
    t0 = time.time()
    embs["text"] = _encode(model, loader_t, t_v2t, "document", disable_cudnn=False)
    print(f"    [AC-AV] text   shape={embs['text'].shape} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Audio (disable cuDNN only for audio Conv1d compatibility)
    ds_aud = ds.select_columns(["id", "audio"])
    loader_a = _make_audio_loader(ds_aud, batch_size)
    t0 = time.time()
    embs["audio"] = _encode(model, loader_a, t_a2v, "query", disable_cudnn=True)
    print(f"    [AC-AV] audio  shape={embs['audio'].shape} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Video + Middle-frame Image via PyAV (zero torchcodec dependency)
    ds_vid = ds.select_columns(["id", "video"])
    t0_prep = time.time()
    loader_v, mid_frames = _make_video_and_midframe(ds_vid, max(1, batch_size // 2))
    print(f"    [AC-AV] PyAV prepared {len(mid_frames)} clips ({time.time()-t0_prep:.1f}s)", flush=True)

    t0 = time.time()
    embs["video"] = _encode(model, loader_v, t_v2t, "query", disable_cudnn=False)
    print(f"    [AC-AV] video  shape={embs['video'].shape} ({time.time()-t0:.1f}s)", flush=True)

    # 4. Image (middle keyframe of each video)
    ds_img = HFDataset.from_dict(
        {"id": [str(i) for i in range(n)], "image": mid_frames},
        features=Features({"id": Value("string"), "image": HFImage()}),
    )
    loader_i = create_dataloader(ds_img, task_metadata=t_i2t.metadata, prompt_type="query", batch_size=batch_size)
    t0 = time.time()
    embs["image"] = _encode(model, loader_i, t_i2t, "query", disable_cudnn=False)
    print(f"    [AC-AV] image  shape={embs['image'].shape} ({time.time()-t0:.1f}s)", flush=True)

    return analyze_embedding_dict(embs, None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ac-items", type=int, default=150)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    if args.out.exists():
        try:
            results = json.loads(args.out.read_text())
        except Exception:
            results = {}

    for mname in args.models:
        existing = results.get(mname, {})
        coco_done = isinstance(existing.get("coco"), dict) and "gap_cosine" in existing["coco"]
        ac_done = isinstance(existing.get("audiocaps_av"), dict) and "gap_cosine" in existing["audiocaps_av"]
        if coco_done and ac_done:
            print(f"\n=== SKIP (already done): {mname} ===", flush=True)
            continue
        print(f"\n================ MODEL: {mname} ================", flush=True)
        entry: dict[str, Any] = dict(existing)
        entry["model"] = mname
        entry["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        entry.pop("load_error", None)
        model = None
        try:
            model = mteb.get_model(mname, device="cuda")
            if not coco_done:
                try:
                    entry["coco"] = eval_coco(model, args.batch_size)
                except Exception as e:
                    print(f"  [COCO FAILED] {e}", flush=True)
                    traceback.print_exc()
                    entry["coco"] = {"error": str(e)}
                results[mname] = entry
                args.out.write_text(json.dumps(results, indent=2))
                print(f"  Saved COCO results to {args.out}", flush=True)
            else:
                print("    [COCO] reusing cached result", flush=True)
            if not ac_done:
                try:
                    entry["audiocaps_av"] = eval_audiocaps_av(model, args.batch_size, max_items=args.ac_items)
                except Exception as e:
                    print(f"  [AC-AV FAILED] {e}", flush=True)
                    traceback.print_exc()
                    entry["audiocaps_av"] = {"error": str(e)}
            else:
                print("    [AC-AV] reusing cached result", flush=True)
        except Exception as e:
            print(f"  [MODEL LOAD FAILED] {e}", flush=True)
            traceback.print_exc()
            entry["load_error"] = str(e)
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        results[mname] = entry
        args.out.write_text(json.dumps(results, indent=2))
        print(f"  Saved incremental results to {args.out}", flush=True)

    print("\nALL MODELS COMPLETED.", flush=True)


if __name__ == "__main__":
    main()
