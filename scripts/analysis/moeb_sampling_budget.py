#!/usr/bin/env python3
"""Video and audio sampling-budget analysis for MOEB omni-embedding models.

Addresses MTEB issue #5362 across five MOEB retrieval tasks:
  - Video (short, ~10s): AudioCapsAVT2VRetrieval (fixed F in {1, 2, 4, 8, 16, 32})
  - Video (long, median ~116s): ActivityNetCaptionsT2VRetrieval
    (fixed F in {1, 2, 4, 8, 16, 32} and FPS in {0.05, 0.1, 0.25, 0.5, 1.0}, max_frames=32)
  - Audio (short, ~10s): AudioCapsT2ARetrieval (2-10s; start, center, uniform multi-crop)
  - Audio (medium, ~23s): ClothoT2ARetrieval.v2 (2-30s; start, center, uniform multi-crop)
  - Audio (long music, ~118s): SongDescriberT2ARetrieval (2-60s; start, center, uniform multi-crop)

Two subcommands:
  - ``run``: run GPU/CPU encoding sweeps and save per-model metrics and wall-clock times to JSON.
  - ``analyze``: aggregate one or more shard JSONs, compute retention, GPU speedup, Spearman rho,
    and Kendall tau (plus optional rank cross-check against official MOEB results), and render
    the 3-panel summary figure.

Examples:
  python scripts/analysis/moeb_sampling_budget.py run \\
      --models LCO-Embedding/LCO-Embedding-Omni-3B Jazzcharles/AuroLA-Omni-3B \\
      --out results/sampling_budget_shard.json

  python scripts/analysis/moeb_sampling_budget.py analyze \\
      --shards results/sampling_budget_shard_*.json \\
      --out-json results/sampling_budget_summary.json \\
      --out-png results/fig_sampling_budget.png
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

TARGET_SR = 16_000

AUDIOCAPS_AV_REPO = "mteb/AudioCaps_AV"
AUDIOCAPS_AV_REV = "5fd062d13a1ea8cdf36923faaacc32c43e6de14e"
AUDIOCAPS_AV_SHARD = "data/test-00000-of-00003.parquet"

ACTIVITYNET_REPO = "mteb/ActivityNet_Captions_val2"
ACTIVITYNET_REV = "e87473c4832ea982bbeca1dde94bbebfa6ea6ada"
ACTIVITYNET_SHARD = "data/test-00000-of-00028.parquet"

CLOTHO_REPO = "mteb/clotho_t2a_v2"
CLOTHO_REV = "b2cd4afaed3837d95fdcded92822171940b21fe3"
CLOTHO_CORPUS_SHARD = "corpus/test-00000-of-00005.parquet"

SONGDESC_REPO = "dukesun99/SongDescriber-T2A"
SONGDESC_REV = "c58ad9b08343e56ce412d4da41accd15bffdbd6d"
SONGDESC_CORPUS_SHARDS = [
    "corpus/test-00000-of-00007.parquet",
    "corpus/test-00001-of-00007.parquet",
]

VIDEO_FIXED_BUDGETS = [1, 2, 4, 8, 16, 32]
ACTIVITYNET_FPS_BUDGETS = [
    ("fps_0.05", 0.05, 32),
    ("fps_0.1", 0.1, 32),
    ("fps_0.25", 0.25, 32),
    ("fps_0.5", 0.5, 32),
    ("fps_1.0", 1.0, 32),
]

AUDIOCAPS_AUDIO_BUDGETS = [
    ("2s_start", 2.0, "start"),
    ("4s_start", 4.0, "start"),
    ("6s_start", 6.0, "start"),
    ("8s_start", 8.0, "start"),
    ("10s_start", 10.0, "start"),
    ("2s_center", 2.0, "center"),
    ("4s_center", 4.0, "center"),
    ("6s_center", 6.0, "center"),
    ("2s_uniform", 2.0, "uniform"),
    ("4s_uniform", 4.0, "uniform"),
    ("6s_uniform", 6.0, "uniform"),
]

CLOTHO_AUDIO_BUDGETS = [
    ("2s_start", 2.0, "start"),
    ("5s_start", 5.0, "start"),
    ("10s_start", 10.0, "start"),
    ("20s_start", 20.0, "start"),
    ("30s_start", 30.0, "start"),
    ("5s_center", 5.0, "center"),
    ("10s_center", 10.0, "center"),
    ("5s_uniform", 5.0, "uniform"),
    ("10s_uniform", 10.0, "uniform"),
]

SONGDESC_AUDIO_BUDGETS = [
    ("2s_start", 2.0, "start"),
    ("5s_start", 5.0, "start"),
    ("10s_start", 10.0, "start"),
    ("20s_start", 20.0, "start"),
    ("30s_start", 30.0, "start"),
    ("60s_start", 60.0, "start"),
    ("10s_center", 10.0, "center"),
    ("30s_center", 30.0, "center"),
    ("10s_uniform", 10.0, "uniform"),
    ("30s_uniform", 30.0, "uniform"),
]

SHORT_NAME = {
    "LCO-Embedding/LCO-Embedding-Omni-3B": "LCO-Omni-3B",
    "LCO-Embedding/LCO-Embedding-Omni-3B-2605": "LCO-Omni-3B-2605",
    "LCO-Embedding/LCO-Embedding-Omni-7B": "LCO-Omni-7B",
    "Jazzcharles/AuroLA-Omni-3B": "AuroLA-Omni-3B",
    "Jazzcharles/AuroLA-Omni-7B": "AuroLA-Omni-7B",
    "Haon-Chen/e5-omni-3B": "e5-omni-3B",
    "Haon-Chen/e5-omni-7B": "e5-omni-7B",
}

OFFICIAL_TASK_MAP = {
    "audiocaps_video": "AudioCapsAVT2VRetrieval",
    "activitynet_video": "ActivityNetCaptionsT2VRetrieval",
    "audiocaps_audio": "AudioCapsT2ARetrieval",
    "clotho_audio": "ClothoT2ARetrieval.v2",
    "songdescriber_audio": "SongDescriberT2ARetrieval",
}


# ── video and audio helpers ──────────────────────────────────────────────────


@dataclass
class _PyAVMetadata:
    num_frames: int
    end_stream_seconds: float
    average_fps: float


@dataclass
class _PyAVFrameBatch:
    data: Any  # torch.Tensor (T, 3, H, W) uint8


class _PreSampledVideoDecoder:
    """VideoDecoder-compatible shim backed by pre-extracted uint8 RGB frames."""

    def __init__(
        self,
        total_source_frames: int,
        duration: float,
        average_fps: float,
        pre_indices: list[int],
        pre_tensor: Any,
    ) -> None:
        self.metadata = _PyAVMetadata(
            num_frames=max(total_source_frames, 1),
            end_stream_seconds=max(duration, 1.0 / max(average_fps, 1.0)),
            average_fps=max(average_fps, 1.0),
        )
        self._pre_indices = pre_indices
        self._pre_tensor = pre_tensor
        self._index_to_pos = {idx: pos for pos, idx in enumerate(pre_indices)}

    def get_frames_at(self, indices: list[int]) -> _PyAVFrameBatch:
        if list(indices) == self._pre_indices:
            return _PyAVFrameBatch(data=self._pre_tensor)
        arr_pre = np.asarray(self._pre_indices, dtype=np.int64)
        positions = [
            self._index_to_pos.get(int(idx), int(np.argmin(np.abs(arr_pre - int(idx)))))
            for idx in indices
        ]
        return _PyAVFrameBatch(data=self._pre_tensor[positions])


class _SimpleDictDataset:
    def __init__(self, rows: list[dict], features: dict) -> None:
        self._rows = rows
        self.features = features

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict:
        return dict(self._rows[idx])


def _extract_raw_bytes(item: Any) -> bytes:
    if isinstance(item, dict) and item.get("bytes") is not None:
        return item["bytes"]
    if isinstance(item, dict) and item.get("path"):
        return Path(item["path"]).read_bytes()
    if isinstance(item, (str, Path)):
        return Path(item).read_bytes()
    raise RuntimeError(f"Unsupported media item type: {type(item)}")


def _probe_video_bytes(raw_bytes: bytes) -> tuple[int, float, float]:
    import av

    container = av.open(io.BytesIO(raw_bytes))
    stream = container.streams.video[0]
    rate = (
        getattr(stream, "average_rate", None)
        or getattr(stream, "guessed_rate", None)
        or getattr(stream, "base_rate", None)
    )
    fps = float(rate) if rate and float(rate) > 0 else 24.0
    n_frames = sum(1 for _ in container.decode(video=0))
    s_dur = getattr(stream, "duration", None)
    s_tb = getattr(stream, "time_base", None)
    dur = float(s_dur * s_tb) if s_dur and s_tb else 0.0
    if dur <= 0.0 and n_frames > 0:
        dur = n_frames / max(fps, 1.0)
    container.close()
    return n_frames, dur, fps


def _decode_video_indices(raw_bytes: bytes, indices: list[int]) -> Any:
    import av
    import torch

    needed = set(indices)
    max_idx = max(needed)
    captured: dict[int, np.ndarray] = {}
    container = av.open(io.BytesIO(raw_bytes))
    last_frame: np.ndarray | None = None
    for i, frame in enumerate(container.decode(video=0)):
        if i in needed:
            arr = frame.to_ndarray(format="rgb24")
            captured[i] = arr
            last_frame = arr
        elif i == max_idx:
            last_frame = frame.to_ndarray(format="rgb24")
        if i >= max_idx and len(captured) == len(needed):
            break
    container.close()
    if not captured and last_frame is None:
        raise RuntimeError("No frames decoded from video")
    fallback = last_frame if last_frame is not None else next(iter(captured.values()))
    picked = [captured.get(idx, fallback) for idx in indices]
    arr = np.stack(picked, axis=0)
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def _decode_audio_full(
    item: Any, target_sr: int = TARGET_SR, max_seconds: float = 125.0
) -> tuple[np.ndarray, float]:
    import av
    import soundfile as sf
    import torch
    import torchaudio

    if isinstance(item, dict) and (item.get("bytes") is not None or item.get("path")):
        raw = (
            item["bytes"]
            if item.get("bytes") is not None
            else Path(item["path"]).read_bytes()
        )
        try:
            array, sr = sf.read(io.BytesIO(raw))
        except Exception:
            container = av.open(io.BytesIO(raw))
            stream = container.streams.audio[0]
            sr = int(stream.rate or target_sr)
            chunks = []
            for frame in container.decode(audio=0):
                a = frame.to_ndarray()
                if a.ndim == 2:
                    a = a.mean(axis=0)
                chunks.append(a.astype(np.float32))
            container.close()
            array = (
                np.concatenate(chunks, axis=0)
                if chunks
                else np.zeros(sr, dtype=np.float32)
            )
    else:
        array = np.asarray(item["array"], dtype=np.float32)
        sr = int(item["sampling_rate"])

    if array.ndim > 1:
        array = array.mean(axis=-1) if array.shape[-1] <= 8 else array.mean(axis=0)
    array = array.astype(np.float32)
    orig_dur = len(array) / float(sr)
    if sr != target_sr:
        t = torch.from_numpy(array).unsqueeze(0)
        t = torchaudio.functional.resample(t, sr, target_sr)
        array = t.squeeze(0).numpy()
    max_len = int(max_seconds * target_sr)
    if len(array) > max_len:
        array = array[:max_len]
    return array, orig_dur


def crop_audio(
    array: np.ndarray,
    sr: int,
    duration_s: float,
    strategy: str,
    n_uniform_segs: int = 3,
) -> np.ndarray:
    """Deterministically crop mono waveform to <= duration_s (start, center, or uniform)."""
    target = int(round(duration_s * sr))
    n = len(array)
    if n <= target:
        return array
    if strategy == "start":
        return array[:target]
    if strategy == "center":
        start = (n - target) // 2
        return array[start : start + target]
    if strategy == "uniform":
        k = n_uniform_segs
        seg_len = target // k
        rem = target - seg_len * k
        starts = np.linspace(0, max(0, n - seg_len), k).round().astype(int)
        parts = []
        for idx, s in enumerate(starts):
            seg = seg_len + (1 if idx < rem else 0)
            s_clamped = min(int(s), max(0, n - seg))
            parts.append(array[s_clamped : s_clamped + seg])
        return np.concatenate(parts, axis=0)
    raise ValueError(f"Unknown crop strategy: {strategy}")


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def _compute_retrieval_metrics(
    q_embs: np.ndarray,
    c_embs: np.ndarray,
    q_ids: list[str],
    c_ids: list[str],
    qrels: dict[str, set[str]],
) -> dict[str, Any]:
    q = _l2_norm(q_embs)
    c = _l2_norm(c_embs)
    sims = q @ c.T
    c_id_to_idx = {cid: i for i, cid in enumerate(c_ids)}

    ndcg10_list: list[float] = []
    r1_list: list[float] = []
    r5_list: list[float] = []
    h5_list: list[float] = []

    for qi, qid in enumerate(q_ids):
        rel_cids = qrels.get(qid, set())
        rel_idxs = {c_id_to_idx[cid] for cid in rel_cids if cid in c_id_to_idx}
        if not rel_idxs:
            continue
        ranked = np.argsort(-sims[qi])
        top10 = ranked[:10]
        top5 = ranked[:5]

        dcg = sum(
            1.0 / math.log2(rank + 2.0)
            for rank, idx in enumerate(top10)
            if int(idx) in rel_idxs
        )
        ideal_hits = min(len(rel_idxs), 10)
        idcg = sum(1.0 / math.log2(r + 2.0) for r in range(ideal_hits))
        ndcg10_list.append(dcg / idcg if idcg > 0 else 0.0)

        hits1 = 1 if int(ranked[0]) in rel_idxs else 0
        hits5 = sum(1 for idx in top5 if int(idx) in rel_idxs)
        r1_list.append(hits1 / float(len(rel_idxs)))
        r5_list.append(hits5 / float(len(rel_idxs)))
        h5_list.append(1.0 if hits5 > 0 else 0.0)

    return {
        "n_queries": len(ndcg10_list),
        "n_corpus": len(c_ids),
        "ndcg_at_10": round(float(np.mean(ndcg10_list)), 4),
        "recall_at_1": round(float(np.mean(r1_list)), 4),
        "recall_at_5": round(float(np.mean(r5_list)), 4),
        "hit_rate_at_5": round(float(np.mean(h5_list)), 4),
    }


def _configure_model_video_budget(
    model: Any,
    *,
    num_frames: int | None,
    fps: float | None,
    max_frames: int | None,
) -> None:
    if hasattr(model, "num_frames"):
        model.num_frames = num_frames
    if hasattr(model, "fps"):
        model.fps = fps
    if hasattr(model, "max_frames"):
        model.max_frames = max_frames


def _configure_model_audio_cap(model: Any, max_seconds: float) -> float:
    model_name = str(
        getattr(model, "model_name", getattr(model, "mteb_model_meta", ""))
    )
    is_jina = (
        "jina" in model_name.lower() or type(model).__name__ == "JinaV5OmniWrapper"
    )
    eff_s = min(max_seconds, 30.0) if is_jina else max_seconds
    cap_samples = int(round(eff_s * TARGET_SR))
    if hasattr(model, "max_samples"):
        model.max_samples = cap_samples
    if hasattr(model, "max_audio_length"):
        model.max_audio_length = cap_samples
    return eff_s


def _timed_encode(
    model: Any,
    loader: Any,
    task: Any,
    prompt_type: str,
    *,
    disable_cudnn: bool = False,
) -> tuple[np.ndarray, float, float]:
    import torch
    from mteb.types import PromptType

    pt = PromptType(prompt_type)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.backends.cudnn.flags(enabled=not disable_cudnn):
        embs = model.encode(
            loader,
            task_metadata=task.metadata,
            hf_split="test",
            hf_subset="default",
            prompt_type=pt,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    else:
        peak_mb = 0.0
    elapsed = time.perf_counter() - t0
    if isinstance(embs, torch.Tensor):
        embs = embs.detach().float().cpu().numpy()
    return np.asarray(embs, dtype=np.float32), elapsed, peak_mb


def _duration_stats(durs: list[float]) -> dict[str, float]:
    arr = np.asarray(durs, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min_s": round(float(arr.min()), 2),
        "p25_s": round(float(np.percentile(arr, 25)), 2),
        "median_s": round(float(np.median(arr)), 2),
        "mean_s": round(float(arr.mean()), 2),
        "p75_s": round(float(np.percentile(arr, 75)), 2),
        "p90_s": round(float(np.percentile(arr, 90)), 2),
        "max_s": round(float(arr.max()), 2),
    }


def _load_parquet_from_hf(repo: str, rev: str, filenames: str | list[str]) -> Any:
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    flist = [filenames] if isinstance(filenames, str) else list(filenames)
    local_files = [
        hf_hub_download(repo_id=repo, filename=fn, repo_type="dataset", revision=rev)
        for fn in flist
    ]
    return load_dataset("parquet", data_files={"test": local_files}, split="test")


def _load_video_dataset_cache(
    repo: str,
    rev: str,
    shard: str,
    max_items: int,
    include_audio: bool = False,
) -> dict[str, Any]:
    from datasets import Audio, Video

    ds = _load_parquet_from_hf(repo, rev, shard)
    ds_raw = ds.cast_column("video", Video(decode=False))
    if include_audio and "audio" in ds_raw.column_names:
        ds_raw = ds_raw.cast_column("audio", Audio(decode=False))

    items: list[dict[str, Any]] = []
    for row in ds_raw:
        if len(items) >= max_items:
            break
        raw_v = _extract_raw_bytes(row["video"])
        n_frames, dur, fps = _probe_video_bytes(raw_v)
        if n_frames <= 0:
            continue
        entry: dict[str, Any] = {
            "id": str(len(items)),
            "caption": str(row["caption"]),
            "video_bytes": raw_v,
            "n_frames": n_frames,
            "duration": dur,
            "fps": fps,
        }
        if include_audio and "audio" in row:
            aud_arr, aud_dur = _decode_audio_full(
                row["audio"], target_sr=TARGET_SR, max_seconds=15.0
            )
            entry["audio_array"] = aud_arr
            entry["audio_duration"] = aud_dur
        items.append(entry)

    return {
        "items": items,
        "video_duration_stats": _duration_stats([x["duration"] for x in items]),
        "audio_duration_stats": _duration_stats([x["audio_duration"] for x in items])
        if include_audio and items and "audio_duration" in items[0]
        else None,
    }


def _load_audio_retrieval_cache(
    repo: str,
    rev: str,
    corpus_shards: list[str],
    max_corpus: int,
    max_seconds: float,
) -> dict[str, Any]:
    from datasets import Audio

    corpus_ds = _load_parquet_from_hf(repo, rev, corpus_shards).cast_column(
        "audio", Audio(decode=False)
    )
    queries_ds = _load_parquet_from_hf(repo, rev, "queries/test-00000-of-00001.parquet")
    qrels_ds = _load_parquet_from_hf(repo, rev, "qrels/test-00000-of-00001.parquet")

    corpus_items: list[dict[str, Any]] = []
    corpus_id_set: set[str] = set()
    for row in corpus_ds:
        if len(corpus_items) >= max_corpus:
            break
        cid = str(row["id"])
        arr, dur = _decode_audio_full(
            row["audio"], target_sr=TARGET_SR, max_seconds=max_seconds
        )
        if len(arr) < 1600:
            continue
        corpus_items.append({"id": cid, "audio_array": arr, "duration": dur})
        corpus_id_set.add(cid)

    qrels_t2a: dict[str, set[str]] = {}
    for row in qrels_ds:
        qid = str(row["query-id"])
        cid = str(row["corpus-id"])
        score = row.get("score", 1)
        if cid in corpus_id_set and (score is None or float(score) > 0):
            qrels_t2a.setdefault(qid, set()).add(cid)

    q_id_to_text = {str(r["id"]): str(r["text"]) for r in queries_ds}
    valid_qids = sorted(qid for qid in qrels_t2a if qid in q_id_to_text)
    query_items = [{"id": qid, "text": q_id_to_text[qid]} for qid in valid_qids]

    qrels_a2t: dict[str, set[str]] = {}
    for qid in valid_qids:
        for cid in qrels_t2a[qid]:
            qrels_a2t.setdefault(cid, set()).add(qid)

    return {
        "corpus": corpus_items,
        "queries": query_items,
        "qrels_t2a": qrels_t2a,
        "qrels_a2t": qrels_a2t,
        "audio_duration_stats": _duration_stats([x["duration"] for x in corpus_items]),
    }


def _eval_video_suite(
    model: Any,
    cache: dict[str, Any],
    task_name: str,
    batch_size: int,
    fixed_budgets: list[int],
    fps_budgets: list[tuple[str, float, int]] | None = None,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset as HFDataset
    from torch.utils.data import DataLoader

    import mteb
    from mteb._create_dataloaders import _custom_collate_fn, create_dataloader
    from mteb.models.modality_collators import frame_indices

    items = cache["items"]
    task = mteb.get_task(task_name)
    ids = [x["id"] for x in items]
    qrels_1to1 = {x["id"]: {x["id"]} for x in items}

    ds_text = HFDataset.from_dict({"id": ids, "text": [x["caption"] for x in items]})
    loader_t = create_dataloader(
        ds_text,
        task_metadata=task.metadata,
        prompt_type="query",
        batch_size=max(batch_size * 4, 16),
    )
    text_embs, text_s, _ = _timed_encode(
        model, loader_t, task, "query", disable_cudnn=False
    )

    # Steady-state GPU warmup
    warm_rows = []
    for x in items[: min(batch_size, len(items))]:
        idxs = frame_indices(x["n_frames"], 4)
        ten = _decode_video_indices(x["video_bytes"], idxs)
        dec = _PreSampledVideoDecoder(x["n_frames"], x["duration"], x["fps"], idxs, ten)
        warm_rows.append({"video": dec, "id": x["id"]})
    _configure_model_video_budget(model, num_frames=4, fps=None, max_frames=None)
    warm_loader = DataLoader(
        _SimpleDictDataset(warm_rows, {"video": {}, "id": None}),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_custom_collate_fn,
    )
    _timed_encode(model, warm_loader, task, "document", disable_cudnn=False)
    del warm_rows, warm_loader
    gc.collect()

    plan: list[tuple[str, str, float, int | None]] = [
        (f"F={f}", "fixed", float(f), None) for f in fixed_budgets
    ]
    if fps_budgets:
        for lbl, fps_val, mf in fps_budgets:
            plan.append((lbl, "fps", float(fps_val), mf))

    budgets_out: dict[str, Any] = {}
    for label, mode, param, max_f in plan:
        rows = []
        actual_frames: list[int] = []
        for x in items:
            if mode == "fixed":
                idxs = frame_indices(x["n_frames"], int(param))
            else:
                target = max(1, int(x["duration"] * param))
                if max_f is not None:
                    target = min(target, max_f)
                target = min(target, x["n_frames"])
                idxs = frame_indices(x["n_frames"], target)
            ten = _decode_video_indices(x["video_bytes"], idxs)
            dec = _PreSampledVideoDecoder(
                x["n_frames"], x["duration"], x["fps"], idxs, ten
            )
            rows.append({"video": dec, "id": x["id"]})
            actual_frames.append(len(idxs))

        if mode == "fixed":
            _configure_model_video_budget(
                model, num_frames=int(param), fps=None, max_frames=None
            )
        else:
            _configure_model_video_budget(
                model, num_frames=None, fps=float(param), max_frames=max_f
            )

        loader = DataLoader(
            _SimpleDictDataset(rows, {"video": {}, "id": None}),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=_custom_collate_fn,
        )
        padded_1_to_2 = False
        try:
            vid_embs, enc_s, peak_mb = _timed_encode(
                model, loader, task, "document", disable_cudnn=False
            )
        except Exception:
            if mode == "fixed" and int(param) == 1:
                padded_1_to_2 = True
                rows_pad = []
                for x in items:
                    mid = x["n_frames"] // 2
                    idxs = [mid, mid]
                    ten = _decode_video_indices(x["video_bytes"], idxs)
                    dec = _PreSampledVideoDecoder(
                        x["n_frames"], x["duration"], x["fps"], idxs, ten
                    )
                    rows_pad.append({"video": dec, "id": x["id"]})
                _configure_model_video_budget(
                    model, num_frames=2, fps=None, max_frames=None
                )
                loader_pad = DataLoader(
                    _SimpleDictDataset(rows_pad, {"video": {}, "id": None}),
                    batch_size=batch_size,
                    shuffle=False,
                    collate_fn=_custom_collate_fn,
                )
                vid_embs, enc_s, peak_mb = _timed_encode(
                    model, loader_pad, task, "document", disable_cudnn=False
                )
                del rows_pad, loader_pad
            else:
                raise

        t2v = _compute_retrieval_metrics(text_embs, vid_embs, ids, ids, qrels_1to1)
        v2t = _compute_retrieval_metrics(vid_embs, text_embs, ids, ids, qrels_1to1)
        budgets_out[label] = {
            "mode": mode,
            "param": param,
            "max_frames": max_f,
            "padded_1_to_2": padded_1_to_2,
            "mean_frames": round(float(np.mean(actual_frames)), 2),
            "median_frames": round(float(np.median(actual_frames)), 2),
            "encode_wall_s": round(enc_s, 3),
            "ms_per_clip": round(1000.0 * enc_s / len(items), 2),
            "peak_vram_mb": round(peak_mb, 1),
            "t2v": t2v,
            "v2t": v2t,
        }
        del rows, loader, vid_embs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "task_name": task_name,
        "n_clips": len(items),
        "batch_size": batch_size,
        "video_duration_stats": cache["video_duration_stats"],
        "text_encode_s": round(text_s, 3),
        "budgets": budgets_out,
    }


def _eval_audio_suite(
    model: Any,
    corpus_items: list[dict[str, Any]],
    query_items: list[dict[str, Any]],
    qrels_t2a: dict[str, set[str]],
    qrels_a2t: dict[str, set[str]],
    duration_stats: dict[str, float],
    task_name: str,
    batch_size: int,
    budgets: list[tuple[str, float, str]],
    n_uniform_segs: int = 3,
) -> dict[str, Any]:
    import torch
    from datasets import Dataset as HFDataset
    from torch.utils.data import DataLoader

    import mteb
    from mteb._create_dataloaders import _custom_collate_fn, create_dataloader

    task = mteb.get_task(task_name)
    q_ids = [x["id"] for x in query_items]
    c_ids = [x["id"] for x in corpus_items]

    ds_text = HFDataset.from_dict(
        {"id": q_ids, "text": [x["text"] for x in query_items]}
    )
    loader_t = create_dataloader(
        ds_text,
        task_metadata=task.metadata,
        prompt_type="query",
        batch_size=max(batch_size * 4, 16),
    )
    text_embs, text_s, _ = _timed_encode(
        model, loader_t, task, "query", disable_cudnn=False
    )

    # Warmup
    _configure_model_audio_cap(model, 10.0)
    warm_rows = [
        {
            "audio": {
                "array": crop_audio(x["audio_array"], TARGET_SR, 4.0, "start"),
                "sampling_rate": TARGET_SR,
                "path": None,
            },
            "id": x["id"],
        }
        for x in corpus_items[: min(batch_size, len(corpus_items))]
    ]
    warm_loader = DataLoader(
        _SimpleDictDataset(warm_rows, {"audio": {}, "id": None}),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_custom_collate_fn,
    )
    _timed_encode(model, warm_loader, task, "document", disable_cudnn=True)
    del warm_rows, warm_loader
    gc.collect()

    budgets_out: dict[str, Any] = {}
    native_cap_logged: float | None = None
    for label, dur_s, strategy in budgets:
        eff_cap_s = _configure_model_audio_cap(model, max(dur_s, 30.0))
        native_cap_logged = eff_cap_s
        eff_dur_s = min(dur_s, eff_cap_s)
        capped = dur_s > eff_cap_s + 1e-6

        rows = []
        actual_durs: list[float] = []
        for x in corpus_items:
            cropped = crop_audio(
                x["audio_array"],
                TARGET_SR,
                eff_dur_s,
                strategy,
                n_uniform_segs=n_uniform_segs,
            )
            rows.append(
                {
                    "audio": {
                        "array": cropped,
                        "sampling_rate": TARGET_SR,
                        "path": None,
                    },
                    "id": x["id"],
                }
            )
            actual_durs.append(len(cropped) / float(TARGET_SR))

        loader = DataLoader(
            _SimpleDictDataset(rows, {"audio": {}, "id": None}),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=_custom_collate_fn,
        )
        aud_embs, enc_s, peak_mb = _timed_encode(
            model, loader, task, "document", disable_cudnn=True
        )
        t2a = _compute_retrieval_metrics(text_embs, aud_embs, q_ids, c_ids, qrels_t2a)
        a2t = _compute_retrieval_metrics(aud_embs, text_embs, c_ids, q_ids, qrels_a2t)
        budgets_out[label] = {
            "requested_s": dur_s,
            "effective_s": eff_dur_s,
            "capped_by_model": capped,
            "strategy": strategy,
            "mean_audio_s": round(float(np.mean(actual_durs)), 2),
            "encode_wall_s": round(enc_s, 3),
            "ms_per_clip": round(1000.0 * enc_s / len(corpus_items), 2),
            "peak_vram_mb": round(peak_mb, 1),
            "t2a": t2a,
            "a2t": a2t,
        }
        del rows, loader, aud_embs
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "task_name": task_name,
        "n_corpus": len(corpus_items),
        "n_queries": len(query_items),
        "batch_size": batch_size,
        "native_audio_cap_s": native_cap_logged,
        "audio_duration_stats": duration_stats,
        "text_encode_s": round(text_s, 3),
        "budgets": budgets_out,
    }


def _cmd_run(args: argparse.Namespace) -> None:
    import torch

    import mteb

    warnings.filterwarnings("ignore")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = (
        json.loads(args.out.read_text()) if args.out.exists() else {}
    )

    ac_cache = _load_video_dataset_cache(
        AUDIOCAPS_AV_REPO,
        AUDIOCAPS_AV_REV,
        AUDIOCAPS_AV_SHARD,
        max_items=args.ac_items,
        include_audio=True,
    )
    anet_cache = _load_video_dataset_cache(
        ACTIVITYNET_REPO,
        ACTIVITYNET_REV,
        ACTIVITYNET_SHARD,
        max_items=args.anet_items,
        include_audio=False,
    )
    clotho_cache = _load_audio_retrieval_cache(
        CLOTHO_REPO,
        CLOTHO_REV,
        [CLOTHO_CORPUS_SHARD],
        max_corpus=args.clotho_items,
        max_seconds=35.0,
    )
    song_cache = _load_audio_retrieval_cache(
        SONGDESC_REPO,
        SONGDESC_REV,
        SONGDESC_CORPUS_SHARDS,
        max_corpus=args.song_items,
        max_seconds=125.0,
    )

    ac_audio_corpus = [
        {
            "id": x["id"],
            "audio_array": x["audio_array"],
            "duration": x["audio_duration"],
        }
        for x in ac_cache["items"]
        if "audio_array" in x
    ]
    ac_audio_queries = [
        {"id": x["id"], "text": x["caption"]}
        for x in ac_cache["items"]
        if "audio_array" in x
    ]
    ac_audio_qrels = {x["id"]: {x["id"]} for x in ac_audio_corpus}
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    for mname in args.models:
        entry: dict[str, Any] = dict(results.get(mname, {}))
        entry["model"] = mname
        entry["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        model = mteb.get_model(mname, device=device)

        def _save() -> None:
            results[mname] = entry
            args.out.write_text(json.dumps(results, indent=2))

        suites = [
            (
                "audiocaps_video",
                lambda: _eval_video_suite(
                    model,
                    ac_cache,
                    "AudioCapsAVT2VRetrieval",
                    args.video_batch_size,
                    VIDEO_FIXED_BUDGETS,
                ),
            ),
            (
                "activitynet_video",
                lambda: _eval_video_suite(
                    model,
                    anet_cache,
                    "ActivityNetCaptionsT2VRetrieval",
                    args.video_batch_size,
                    VIDEO_FIXED_BUDGETS,
                    ACTIVITYNET_FPS_BUDGETS,
                ),
            ),
            (
                "audiocaps_audio",
                lambda: _eval_audio_suite(
                    model,
                    ac_audio_corpus,
                    ac_audio_queries,
                    ac_audio_qrels,
                    ac_audio_qrels,
                    ac_cache["audio_duration_stats"],
                    "AudioCapsT2ARetrieval",
                    args.audio_batch_size,
                    AUDIOCAPS_AUDIO_BUDGETS,
                    n_uniform_segs=2,
                ),
            ),
            (
                "clotho_audio",
                lambda: _eval_audio_suite(
                    model,
                    clotho_cache["corpus"],
                    clotho_cache["queries"],
                    clotho_cache["qrels_t2a"],
                    clotho_cache["qrels_a2t"],
                    clotho_cache["audio_duration_stats"],
                    "ClothoT2ARetrieval.v2",
                    args.audio_batch_size,
                    CLOTHO_AUDIO_BUDGETS,
                    n_uniform_segs=3,
                ),
            ),
            (
                "songdescriber_audio",
                lambda: _eval_audio_suite(
                    model,
                    song_cache["corpus"],
                    song_cache["queries"],
                    song_cache["qrels_t2a"],
                    song_cache["qrels_a2t"],
                    song_cache["audio_duration_stats"],
                    "SongDescriberT2ARetrieval",
                    args.audio_batch_size,
                    SONGDESC_AUDIO_BUDGETS,
                    n_uniform_segs=3,
                ),
            ),
        ]
        try:
            for key, fn in suites:
                if isinstance(entry.get(key), dict) and "budgets" in entry[key]:
                    continue
                try:
                    entry[key] = fn()
                except Exception as exc:
                    traceback.print_exc()
                    entry[key] = {"error": str(exc)}
                _save()
        finally:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ── aggregation and plotting ─────────────────────────────────────────────────


def _short(model: str) -> str:
    return SHORT_NAME.get(model, model.split("/")[-1])


def _official_score(flat_dir: Path | None, model: str, task_name: str) -> float | None:
    if flat_dir is None or not flat_dir.exists():
        return None
    mdir = flat_dir / model.replace("/", "__")
    if not mdir.exists():
        return None
    hits = list(mdir.rglob(f"{task_name}.json"))
    if not hits:
        return None
    data = json.loads(hits[0].read_text())
    return float(data["scores"]["test"][0]["main_score"])


def _primary_score(budget_entry: dict[str, Any], modality: str) -> float:
    return float(budget_entry["t2v" if modality == "video" else "t2a"]["ndcg_at_10"])


def _load_merged(shard_paths: list[Path]) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    datasets_meta = [
        ("audiocaps_video", "video", "F=32", 0.10),
        ("activitynet_video", "video", "F=32", 0.15),
        ("audiocaps_audio", "audio", "10s_start", 0.10),
        ("clotho_audio", "audio", "30s_start", 0.10),
        ("songdescriber_audio", "audio", "30s_start", 0.08),
    ]
    for path in shard_paths:
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        for mname, mv in raw.items():
            if not isinstance(mv, dict):
                continue
            cur = merged.setdefault(mname, {"model": mname, "short": _short(mname)})
            for ds, mod, ref_b, min_ref in datasets_meta:
                block = mv.get(ds)
                if not isinstance(block, dict) or ref_b not in block.get("budgets", {}):
                    continue
                if _primary_score(block["budgets"][ref_b], mod) < min_ref:
                    continue
                if ds not in cur or len(block["budgets"]) >= len(cur[ds]["budgets"]):
                    cur[ds] = block
    return {
        m: v for m, v in merged.items() if any(k in v for k, _, _, _ in datasets_meta)
    }


def _summarize_dataset(
    merged: dict[str, dict[str, Any]],
    ds: str,
    modality: str,
    ref_budget: str,
    budget_order: list[str],
    flat_dir: Path | None,
) -> dict[str, Any]:
    models = sorted(
        [m for m, v in merged.items() if ds in v and ref_budget in v[ds]["budgets"]],
        key=lambda m: _primary_score(merged[m][ds]["budgets"][ref_budget], modality),
    )
    if not models:
        return {"n_models": 0, "models": [], "budgets": {}}

    ref_scores = np.array(
        [_primary_score(merged[m][ds]["budgets"][ref_budget], modality) for m in models]
    )
    ref_walls = np.array(
        [float(merged[m][ds]["budgets"][ref_budget]["encode_wall_s"]) for m in models]
    )

    off_pairs = []
    for m, sc in zip(models, ref_scores):
        osc = _official_score(flat_dir, m, OFFICIAL_TASK_MAP[ds])
        if osc is not None:
            off_pairs.append((float(sc), float(osc)))
    official_rho = None
    if len(off_pairs) >= 3:
        res = stats.spearmanr([x[0] for x in off_pairs], [x[1] for x in off_pairs])
        official_rho = {
            "n": len(off_pairs),
            "rho": round(float(res.statistic), 4),
            "p": float(res.pvalue),
        }

    out_budgets: dict[str, Any] = {}
    for b in budget_order:
        if not all(b in merged[m][ds]["budgets"] for m in models):
            continue
        scores = np.array(
            [_primary_score(merged[m][ds]["budgets"][b], modality) for m in models]
        )
        walls = np.array(
            [float(merged[m][ds]["budgets"][b]["encode_wall_s"]) for m in models]
        )
        ret = scores / ref_scores
        spd = ref_walls / walls
        sp = stats.spearmanr(scores, ref_scores) if len(models) >= 3 else None
        kt = stats.kendalltau(scores, ref_scores) if len(models) >= 3 else None
        mean_frames = None
        if modality == "video":
            mfs = [merged[m][ds]["budgets"][b].get("mean_frames") for m in models]
            if all(x is not None for x in mfs):
                mean_frames = round(float(np.mean(mfs)), 2)

        out_budgets[b] = {
            "mean_ndcg10": round(float(scores.mean()), 4),
            "std_ndcg10": round(
                float(scores.std(ddof=1)) if len(scores) > 1 else 0.0, 4
            ),
            "retention_pct": round(float(ret.mean() * 100.0), 2),
            "min_retention_pct": round(float(ret.min() * 100.0), 2),
            "max_drop_pts": round(float((ref_scores - scores).max() * 100.0), 2),
            "mean_speedup": round(float(spd.mean()), 2),
            "median_speedup": round(float(np.median(spd)), 2),
            "spearman_rho": round(float(sp.statistic), 4) if sp else float("nan"),
            "spearman_p": round(float(sp.pvalue), 5) if sp else float("nan"),
            "kendall_tau": round(float(kt.statistic), 4) if kt else float("nan"),
            "kendall_p": round(float(kt.pvalue), 5) if kt else float("nan"),
            "mean_frames": mean_frames,
            "per_model_ndcg10": {
                _short(m): round(float(s), 4) for m, s in zip(models, scores)
            },
            "per_model_wall_s": {
                _short(m): round(float(w), 2) for m, w in zip(models, walls)
            },
            "per_model_speedup": {
                _short(m): round(float(v), 2) for m, v in zip(models, spd)
            },
        }

    return {
        "n_models": len(models),
        "models": [_short(m) for m in models],
        "ref_budget": ref_budget,
        "official_leaderboard_crosscheck": official_rho,
        "budgets": out_budgets,
    }


def _make_figure(summary: dict[str, Any], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#d0d7de",
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.15, wspace=0.27)

    # Panel A: Video Frame Budget (Fixed-F vs FPS)
    ax = axes[0]
    ac_v = summary["audiocaps_video"]
    an_v = summary["activitynet_video"]
    f_keys = ["F=1", "F=2", "F=4", "F=8", "F=16", "F=32"]
    f_nums = [1, 2, 4, 8, 16, 32]

    ax.plot(
        f_nums,
        [ac_v["budgets"][k]["retention_pct"] for k in f_keys],
        "-o",
        color="#1f77b4",
        lw=2.2,
        ms=6.5,
        label=f"AudioCaps_AV (~10s, n={ac_v['n_models']})",
    )
    ax.plot(
        f_nums,
        [an_v["budgets"][k]["retention_pct"] for k in f_keys],
        "-s",
        color="#d62728",
        lw=2.2,
        ms=6.5,
        label=f"ActivityNet (~116s, n={an_v['n_models']})",
    )

    fps_keys = [k for k in ("fps_0.25", "fps_0.5", "fps_1.0") if k in an_v["budgets"]]
    if fps_keys:
        fps_x = [an_v["budgets"][k]["mean_frames"] for k in fps_keys]
        fps_y = [an_v["budgets"][k]["retention_pct"] for k in fps_keys]
        ax.scatter(
            fps_x,
            fps_y,
            marker="D",
            s=58,
            color="#ff7f0e",
            edgecolors="#333333",
            linewidths=0.8,
            zorder=5,
            label="ActivityNet FPS (0.25/0.5/1.0)",
        )
        pos_map = {
            "fps_0.25": (8.2, 104.8),
            "fps_0.5": (25.0, 105.8),
            "fps_1.0": (25.5, 87.0),
        }
        for k, fx, fy in zip(fps_keys, fps_x, fps_y):
            spd_k = an_v["budgets"][k]["mean_speedup"]
            ax.annotate(
                f"{k.replace('fps_', 'fps=')} ({spd_k:.2f}×)",
                xy=(fx, fy),
                xytext=pos_map[k],
                fontsize=7.3,
                color="#b35200",
                ha="center",
                arrowprops={"arrowstyle": "->", "color": "#b35200", "lw": 0.8},
            )

    an8 = an_v["budgets"]["F=8"]
    an16 = an_v["budgets"]["F=16"]
    ac8 = ac_v["budgets"]["F=8"]
    ax.annotate(
        f"F=8: {ac8['mean_speedup']:.1f}×\nAC ρ={ac8['spearman_rho']:.2f}\nAN ρ={an8['spearman_rho']:.2f}",
        xy=(8, an8["retention_pct"]),
        xytext=(4.7, 74.5),
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "#fff8e6",
            "ec": "#d9a441",
            "lw": 0.8,
        },
        arrowprops={"arrowstyle": "->", "color": "#666666", "lw": 0.9},
    )
    ax.annotate(
        f"F=16 Pareto sweet spot\n{an16['mean_speedup']:.1f}× | ret={an16['retention_pct']:.1f}%\nAN ρ={an16['spearman_rho']:.2f}, AC ρ={ac_v['budgets']['F=16']['spearman_rho']:.2f}",
        xy=(16, an16["retention_pct"]),
        xytext=(10.2, 66.5),
        fontsize=7.8,
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "#eef6ff",
            "ec": "#1f77b4",
            "lw": 0.8,
        },
        arrowprops={"arrowstyle": "->", "color": "#1f77b4", "lw": 1.0},
    )
    ax.axhline(95.0, color="#888888", ls="--", lw=0.9, alpha=0.7)
    ax.set_xscale("log", base=2)
    ax.set_xticks(f_nums)
    ax.set_xticklabels([str(x) for x in f_nums])
    ax.set_ylim(50, 109)
    ax.set_xlabel("Frames per Video (log₂ scale)")
    ax.set_ylabel("Mean nDCG@10 Retention (% of F=32)")
    ax.set_title("A. Video Frame Budget: Fixed-F vs. FPS")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Audio Duration & Uniform Multi-Crop
    ax = axes[1]
    sd = summary["songdescriber_audio"]
    cl = summary["clotho_audio"]

    sd_keys = [
        "2s_start",
        "5s_start",
        "10s_start",
        "20s_start",
        "30s_start",
        "60s_start",
    ]
    cl_keys = ["2s_start", "5s_start", "10s_start", "20s_start", "30s_start"]
    ax.plot(
        [2, 5, 10, 20, 30, 60],
        [sd["budgets"][k]["retention_pct"] for k in sd_keys],
        "-o",
        color="#9467bd",
        lw=2.2,
        ms=6.2,
        label=f"SongDescriber start (~118s, n={sd['n_models']})",
    )
    ax.plot(
        [2, 5, 10, 20, 30],
        [cl["budgets"][k]["retention_pct"] for k in cl_keys],
        "--s",
        color="#2ca02c",
        lw=1.8,
        ms=5.5,
        alpha=0.85,
        label=f"Clotho.v2 start (~23s, n={cl['n_models']})",
    )
    ax.scatter(
        [10, 30],
        [
            sd["budgets"]["10s_center"]["retention_pct"],
            sd["budgets"]["30s_center"]["retention_pct"],
        ],
        marker="^",
        s=70,
        color="#17becf",
        edgecolors="#222",
        lw=0.8,
        zorder=5,
        label="SongDescriber center crop",
    )
    ax.scatter(
        [10, 30],
        [
            sd["budgets"]["10s_uniform"]["retention_pct"],
            sd["budgets"]["30s_uniform"]["retention_pct"],
        ],
        marker="*",
        s=135,
        color="#e31a1c",
        edgecolors="#222",
        lw=0.7,
        zorder=6,
        label="SongDescriber uniform multi-crop",
    )
    u10 = sd["budgets"]["10s_uniform"]
    s10 = sd["budgets"]["10s_start"]
    u30 = sd["budgets"]["30s_uniform"]
    gain10 = (u10["mean_ndcg10"] - s10["mean_ndcg10"]) * 100.0
    ax.annotate(
        f"10s uniform: {u10['retention_pct']:.1f}%\n(+{gain10:.1f} nDCG vs 10s start,\nρ={u10['spearman_rho']:.2f}, {u10['mean_speedup']:.1f}×)",
        xy=(10, u10["retention_pct"]),
        xytext=(13.5, 58.0),
        fontsize=7.7,
        bbox={
            "boxstyle": "round,pad=0.25",
            "fc": "#fff0f0",
            "ec": "#e31a1c",
            "lw": 0.8,
        },
        arrowprops={"arrowstyle": "->", "color": "#e31a1c", "lw": 1.0},
    )
    ax.annotate(
        f"30s uniform: {u30['retention_pct']:.1f}%\n(beats 60s start, ρ={u30['spearman_rho']:.2f})",
        xy=(30, u30["retention_pct"] + 0.8),
        xytext=(34.0, 110.5),
        fontsize=7.7,
        ha="center",
        color="#a50f15",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#e31a1c", "lw": 0.9},
    )
    ax.axhline(100.0, color="#888888", ls="--", lw=0.9, alpha=0.7)
    ax.set_xlim(0, 64)
    ax.set_ylim(40, 119)
    ax.set_xlabel("Audio Budget (seconds encoded per clip)")
    ax.set_ylabel("Mean nDCG@10 Retention (% of full ref)")
    ax.set_title("B. Audio Duration & Uniform Multi-Crop")
    ax.grid(True, ls=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=7.6)

    # Panel C: Speedup by Encoder Architecture
    ax = axes[2]
    all_models = list(
        dict.fromkeys(
            summary["activitynet_video"]["models"]
            + summary["clotho_audio"]["models"]
            + summary["songdescriber_audio"]["models"]
        )
    )
    all_models.sort(
        key=lambda m: max(
            summary["activitynet_video"]["budgets"]["F=8"]["per_model_speedup"].get(
                m, 0.0
            ),
            summary["clotho_audio"]["budgets"]["10s_start"]["per_model_speedup"].get(
                m, 0.0
            ),
            summary["songdescriber_audio"]["budgets"]["10s_uniform"][
                "per_model_speedup"
            ].get(m, 0.0),
        ),
        reverse=True,
    )
    y_pos = np.arange(len(all_models))
    h = 0.25
    vid_spd = [
        summary["activitynet_video"]["budgets"]["F=8"]["per_model_speedup"].get(m, 0.0)
        for m in all_models
    ]
    aud_cl_spd = [
        summary["clotho_audio"]["budgets"]["10s_start"]["per_model_speedup"].get(m, 0.0)
        for m in all_models
    ]
    aud_sd_spd = [
        summary["songdescriber_audio"]["budgets"]["10s_uniform"][
            "per_model_speedup"
        ].get(m, 0.0)
        for m in all_models
    ]

    bars1 = ax.barh(
        y_pos + h,
        vid_spd,
        height=h,
        color="#1f77b4",
        label="Video: F=8 vs F=32 (ActivityNet)",
    )
    bars2 = ax.barh(
        y_pos,
        aud_cl_spd,
        height=h,
        color="#2ca02c",
        label="Audio ≤30s: 10s vs 30s (Clotho)",
    )
    bars3 = ax.barh(
        y_pos - h,
        aud_sd_spd,
        height=h,
        color="#e31a1c",
        alpha=0.85,
        label="Audio >30s: 10s unif vs 60s (SongDesc)",
    )
    for bars in (bars1, bars2, bars3):
        for bar in bars:
            w = bar.get_width()
            if w > 0.05:
                ax.text(
                    w + 0.12,
                    bar.get_y() + bar.get_height() / 2,
                    f"{w:.1f}×",
                    va="center",
                    ha="left",
                    fontsize=7.5,
                )
    ax.axvline(1.0, color="#666666", ls="--", lw=0.9, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(all_models, fontsize=8.5)
    ax.set_xlim(0, max(max(vid_spd + aud_cl_spd + aud_sd_spd) * 1.24, 7.5))
    ax.set_xlabel("Measured GPU Encoding Speedup (×)")
    ax.set_title("C. Speedup by Encoder Architecture")
    ax.grid(True, axis="x", ls=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=7.4)

    fig.suptitle(
        f"MOEB Sampling Budget Analysis (#5362): Video Frames ({an_v['n_models']} Omni Models) & Audio Duration/Crop ({sd['n_models']} Omni Models)",
        fontsize=12.0,
        fontweight="bold",
        y=0.95,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def _cmd_analyze(args: argparse.Namespace) -> None:
    merged = _load_merged([Path(p) for p in args.shards])
    flat_dir = Path(args.flat_results) if args.flat_results else None

    summary = {
        "models_loaded": {
            m: sorted(k for k in v if k not in ("model", "short"))
            for m, v in merged.items()
        },
        "audiocaps_video": _summarize_dataset(
            merged,
            "audiocaps_video",
            "video",
            "F=32",
            ["F=1", "F=2", "F=4", "F=8", "F=16", "F=32"],
            flat_dir,
        ),
        "activitynet_video": _summarize_dataset(
            merged,
            "activitynet_video",
            "video",
            "F=32",
            [
                "F=1",
                "F=2",
                "F=4",
                "F=8",
                "F=16",
                "F=32",
                "fps_0.05",
                "fps_0.1",
                "fps_0.25",
                "fps_0.5",
                "fps_1.0",
            ],
            flat_dir,
        ),
        "audiocaps_audio": _summarize_dataset(
            merged,
            "audiocaps_audio",
            "audio",
            "10s_start",
            [b[0] for b in AUDIOCAPS_AUDIO_BUDGETS],
            flat_dir,
        ),
        "clotho_audio": _summarize_dataset(
            merged,
            "clotho_audio",
            "audio",
            "30s_start",
            [b[0] for b in CLOTHO_AUDIO_BUDGETS],
            flat_dir,
        ),
        "songdescriber_audio": _summarize_dataset(
            merged,
            "songdescriber_audio",
            "audio",
            "60s_start",
            [b[0] for b in SONGDESC_AUDIO_BUDGETS],
            flat_dir,
        ),
    }

    if args.out_json:
        out_json = Path(args.out_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2))
    if args.out_png:
        _make_figure(summary, Path(args.out_png))
    for ds in (
        "audiocaps_video",
        "activitynet_video",
        "audiocaps_audio",
        "clotho_audio",
        "songdescriber_audio",
    ):
        s = summary[ds]
        print(f"{ds:20s}: n={s['n_models']} ({s['models']})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run video and audio sampling-budget sweeps")
    p_run.add_argument("--models", nargs="+", required=True)
    p_run.add_argument("--video-batch-size", type=int, default=2)
    p_run.add_argument("--audio-batch-size", type=int, default=4)
    p_run.add_argument("--ac-items", type=int, default=200)
    p_run.add_argument("--anet-items", type=int, default=150)
    p_run.add_argument("--clotho-items", type=int, default=200)
    p_run.add_argument("--song-items", type=int, default=200)
    p_run.add_argument("--device", default=None)
    p_run.add_argument("--out", type=Path, required=True)
    p_run.set_defaults(func=_cmd_run)

    p_ana = sub.add_parser("analyze", help="Aggregate shard JSONs and plot results")
    p_ana.add_argument("--shards", nargs="+", required=True)
    p_ana.add_argument("--flat-results", default=None)
    p_ana.add_argument("--out-json", default=None)
    p_ana.add_argument("--out-png", default=None)
    p_ana.set_defaults(func=_cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
