"""Run official MTEB(eng, v2) with MP-HDC's native P1/P2 code on Colab.

The encoder computes only P1 and P2. It returns a 2,048-dimensional float
embedding [P1, sqrt(2)*P2], which has the same cosine geometry as the current
3,072-dimensional repeated-plane representation. The native packed code is
still 2,048 bits (256 bytes) per text. MTEB's standard evaluator and scorer are
used; ResultCache saves completed tasks under the chosen Drive folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

MODEL_NAME = "DanielStrandt/MP-HDC"
MODEL_REVISION = "b9cee4a0d74f83a3c75e81887d6a2819d924db87"
RUNTIME_REVISION = "666738f9bc51c17c362f470348868c0cee291c22"
ARTIFACT_URL = (
    "https://raw.githubusercontent.com/DanielStrandt/MP-HDC/"
    f"{MODEL_REVISION}/model_eval/mp_hdc_v45.npz"
)
ARTIFACT_SHA256 = "0d7ea5ed61e1fe1c31f6d51f3e4f1597f3cb2bd9cda0aeb8bfcd02f4677e8f2f"
ACTIVE_WEIGHTS = (1, 2, 0, 0, 0)
CELLS = 1024
EMBED_DIM = CELLS * 2
NATIVE_CODE_BITS = 2 * CELLS
NATIVE_CODE_BYTES = NATIVE_CODE_BITS // 8
BENCHMARK_NAME = "MTEB(eng, v2)"
MTEB_VERSION_PIN = "2.27.33"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _resolve_artifact(path: str | Path | None, cache_dir: Path) -> Path:
    if path is not None:
        target = Path(path)
    else:
        target = cache_dir / f"mp_hdc_v45_{MODEL_REVISION}.npz"
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".download")
            urllib.request.urlretrieve(ARTIFACT_URL, temporary)
            temporary.replace(target)
    if not target.is_file():
        raise FileNotFoundError(target)
    digest = _sha256(target)
    if digest != ARTIFACT_SHA256:
        raise RuntimeError(f"Artifact SHA-256 mismatch: {digest}")
    return target


def _text_items(batch: Any) -> list[str]:
    if isinstance(batch, str):
        return [batch]
    if isinstance(batch, Mapping):
        texts = batch.get("text")
        titles = batch.get("title")
        if isinstance(texts, str):
            title = titles if isinstance(titles, str) else ""
            return [(title + " " + texts).strip()]
        if isinstance(texts, (list, tuple)):
            if titles is None:
                titles = [""] * len(texts)
            elif isinstance(titles, str):
                titles = [titles] * len(texts)
            if not isinstance(titles, (list, tuple)) or len(titles) != len(texts):
                raise ValueError("MTEB title/text batch lengths do not match")
            out = []
            for title, text in zip(titles, texts, strict=True):
                if not isinstance(title, str) or not isinstance(text, str):
                    raise TypeError("MTEB title and text values must be strings")
                out.append((title + " " + text).strip())
            return out
        raise TypeError("Expected an MTEB mapping with a text field")
    if isinstance(batch, (list, tuple)):
        out = []
        for item in batch:
            out.extend(_text_items(item))
        return out
    raise TypeError(f"Unsupported MTEB batch type: {type(batch).__name__}")


class P1P2Encoder:
    """MTEB encoder that never computes, exports, or scores P3/P4/P5."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        revision: str | None = MODEL_REVISION,
        *,
        artifact_path: str | Path | None = None,
        device: str = "auto",
        batch_size: int = 512,
        memmap_dir: str | Path = "/content/mp_hdc_mteb_vectors",
        memmap_threshold: int = 100_000,
    ) -> None:
        import torch
        from mteb.models import ModelMeta
        from mteb.types import OutputDType
        from mp_hdc_inference import HDCEncoder

        if model_name != MODEL_NAME or revision != MODEL_REVISION:
            raise ValueError("Only the pinned MP-HDC artifact revision is supported")
        if batch_size < 1 or memmap_threshold < 1:
            raise ValueError("batch_size and memmap_threshold must be positive")
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but this runtime has no CUDA device")
        self.device = torch.device(device)
        if self.device.type == "cuda":
            # Keep sign decisions stable relative to the validated FP32 runtime.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.batch_size = int(batch_size)
        self.memmap_dir = Path(memmap_dir)
        self.memmap_threshold = int(memmap_threshold)
        cache = Path(os.environ.get("MP_HDC_CACHE_DIR", Path.home() / ".cache" / "mp-hdc"))
        artifact_path = _resolve_artifact(artifact_path, cache)
        self.encoder = HDCEncoder.load(str(artifact_path), weights=ACTIVE_WEIGHTS)
        self.native = self.encoder.native
        if self.encoder.weights != ACTIVE_WEIGHTS or self.native.cfg.cells != CELLS:
            raise RuntimeError("Artifact does not match the frozen P1/P2 profile")
        # HDCEncoder.load verifies the artifact fingerprint first. Drop the
        # inactive three-plane head weights immediately; only the P1 slice and
        # the separate lexical P2 head remain reachable to this evaluator.
        active_hw = np.array(self.native.hw[:, :CELLS], copy=True, order="C")
        active_hb = np.array(self.native.hb[:CELLS], copy=True, order="C")
        active_hw.flags.writeable = False
        active_hb.flags.writeable = False
        self.native.hw = active_hw
        self.native.hb = active_hb
        self.native._arrays["hw"] = active_hw
        self.native._arrays["hb"] = active_hb
        self._memmap_paths: list[Path] = []
        self._gpu = None
        if self.device.type == "cuda":
            self._init_gpu()

        # This is a truthful MTEB vector dimension. The compact source code is
        # 256 bytes, while the dense API coordinates are 2,048 float values.
        self.mteb_model_meta = ModelMeta(
            loader=P1P2Encoder,
            name=model_name,
            revision=revision,
            release_date="2026-12-02",
            languages=["eng-Latn"],
            n_parameters=15_023_616,
            memory_usage_mb=60,
            embed_dim=EMBED_DIM,
            max_tokens=192,
            license="cc-by-nc-nd-4.0",
            open_weights=True,
            public_training_code=None,
            public_training_data=None,
            reference=None,
            citation=None,
            similarity_fn_name="cosine",
            framework=["NumPy", "PyTorch"],
            use_instructions=False,
            training_datasets=None,
            output_dtypes=[OutputDType.FLOAT32],
            extra_requirements_groups=None,
        )

    def _init_gpu(self) -> None:
        torch = self.torch
        n = self.native
        # The full five-plane head is deliberately not copied to the device.
        self._gpu = {
            "lex": torch.tensor(np.asarray(n.lex_table), device=self.device),
            "ctx": torch.tensor(np.asarray(n.ctx_table), device=self.device),
            "roles": torch.tensor(n.roles, device=self.device, dtype=torch.int32),
            "lw": torch.tensor(n.lw, device=self.device),
            "lb": torch.tensor(n.lb, device=self.device),
            "hw_p1": torch.tensor(n.hw, device=self.device),
            "hb_p1": torch.tensor(n.hb, device=self.device),
            "compress": (
                torch.tensor(n.compress, device=self.device)
                if n.compress is not None
                else None
            ),
            "rot1": torch.tensor(n.rot1, device=self.device, dtype=torch.long),
            "rot17": torch.tensor(n.rot17, device=self.device, dtype=torch.long),
        }

    def _encode_cpu(self, texts: list[str], role: str) -> np.ndarray:
        n = self.native
        length = self.encoder._length(role)
        rows = self.encoder._rows(texts, length)
        features = [n.features(row) for row in rows]
        lex = np.stack([x[0] for x in features]).astype(np.float32, copy=False)
        z = np.stack([x[1] for x in features]).astype(np.float32, copy=False)
        lex = n.norm(lex, n.cfg.width) @ n.lw + n.lb
        if n.compress is not None:
            z = z @ n.compress
        z = n.norm(z, n.cfg.bottleneck)
        # Only the first 1,024 output columns (P1) are evaluated.
        p1_logits = z @ n.hw[:, :CELLS] + n.hb[:CELLS]
        # P2 is the separate lexical head. The remaining three planes are
        # neither projected nor materialized.
        p2_logits = lex
        return self._dense_active(p1_logits >= 0, p2_logits >= 0)

    def _encode_gpu(self, texts: list[str], role: str) -> np.ndarray:
        torch = self.torch
        g = self._gpu
        n = self.native
        rows = self.encoder._rows(texts, self.encoder._length(role))
        max_len = max(1, max(map(len, rows), default=1))
        ids_np = np.full((len(rows), max_len), n.cfg.pad_id, dtype=np.int64)
        for i, row in enumerate(rows):
            ids_np[i, : len(row)] = row
        ids = torch.as_tensor(ids_np, device=self.device, dtype=torch.long)
        batch, seq_len = ids.shape
        with torch.inference_mode():
            x = g["ctx"][ids].to(torch.int32)
            lex = g["lex"][ids].to(torch.int32).sum(dim=1).to(torch.float32)
            valid = (ids != n.cfg.pad_id) & (ids != n.cfg.unk_id)
            count = valid.sum(dim=1).clamp_min(1).to(torch.float32).unsqueeze(1)

            # These are the shared input features used by the native encoder.
            a = x.sum(dim=1, dtype=torch.int32).to(torch.float32) / (64.0 * count)
            pos = torch.arange(seq_len, device=self.device) % 8
            role_vectors = g["roles"][pos].unsqueeze(0)
            b = (x * role_vectors).sum(dim=1, dtype=torch.int32).to(torch.float32) / (64.0 * count)
            if seq_len > 1:
                old = x[:, :-1, :].index_select(2, g["rot1"])
                c = (x[:, 1:, :] * old).sum(dim=1, dtype=torch.int32).to(torch.float32)
            else:
                c = torch.zeros((batch, n.cfg.context_width or n.cfg.width), device=self.device, dtype=torch.float32)
            c = c / (1024.0 * count)
            if seq_len > 2:
                old = x[:, :-2, :].index_select(2, g["rot17"])
                d = (x[:, 2:, :] * old).sum(dim=1, dtype=torch.int32).to(torch.float32)
            else:
                d = torch.zeros((batch, n.cfg.context_width or n.cfg.width), device=self.device, dtype=torch.float32)
            d = d / (1024.0 * count)
            z = torch.cat((a, b, c, d), dim=1)
            if g["compress"] is not None:
                z = z @ g["compress"]
            z_norm = z * (n.cfg.bottleneck**0.5) / torch.linalg.vector_norm(
                z, dim=1, keepdim=True
            ).clamp_min(1e-8)
            lex_norm = lex * (n.cfg.width**0.5) / torch.linalg.vector_norm(
                lex, dim=1, keepdim=True
            ).clamp_min(1e-8)
            p1_logits = z_norm @ g["hw_p1"] + g["hb_p1"]
            p2_logits = lex_norm @ g["lw"] + g["lb"]
            p1 = (p1_logits >= 0).cpu().numpy()
            p2 = (p2_logits >= 0).cpu().numpy()
        return self._dense_active(p1, p2)

    @staticmethod
    def _dense_active(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        # [P1, sqrt(2)*P2] / sqrt(3*1024) preserves the weighted
        # Hamming/cosine geometry of [P1, P2, P2] without duplicate coordinates.
        # Float32 reduction order can make final similarities differ by ~1e-6.
        scale1 = np.float32(1.0 / np.sqrt(3.0 * CELLS))
        scale2 = np.float32(np.sqrt(2.0 / (3.0 * CELLS)))
        out = np.empty((len(p1), EMBED_DIM), dtype=np.float32)
        out[:, :CELLS] = np.where(p1, scale1, -scale1)
        out[:, CELLS:] = np.where(p2, scale2, -scale2)
        return out

    def _encode_batch(self, texts: list[str], role: str) -> np.ndarray:
        chunks = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            vectors = (
                self._encode_gpu(batch, role)
                if self.device.type == "cuda"
                else self._encode_cpu(batch, role)
            )
            chunks.append(vectors)
        if not chunks:
            return np.empty((0, EMBED_DIM), dtype=np.float32)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)

    def encode(
        self,
        inputs: Any,
        *,
        prompt_type: Any = None,
        task_metadata: Any = None,
        hf_split: str | None = None,
        hf_subset: str | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        del task_metadata, hf_split, hf_subset
        batch_size = int(kwargs.get("batch_size", self.batch_size))
        prior = self.batch_size
        self.batch_size = batch_size
        role_value = getattr(prompt_type, "value", prompt_type)
        role = "query" if str(role_value).lower() in {"query", "question"} else "document"
        try:
            dataset = getattr(inputs, "dataset", None)
            if dataset is None or not hasattr(inputs, "__iter__"):
                texts = _text_items(inputs)
                return self._encode_batch(texts, role)

            expected = len(dataset)
            if expected < self.memmap_threshold:
                batches = [self._encode_batch(_text_items(b), role) for b in inputs]
                return (
                    np.concatenate(batches, axis=0)
                    if batches
                    else np.empty((0, EMBED_DIM), np.float32)
                )

            self.memmap_dir.mkdir(parents=True, exist_ok=True)
            path = self.memmap_dir / f"{time.time_ns()}_{expected}_{role}.f32"
            out = np.memmap(path, mode="w+", dtype=np.float32, shape=(expected, EMBED_DIM))
            self._memmap_paths.append(path)
            offset = 0
            for batch in inputs:
                vectors = self._encode_batch(_text_items(batch), role)
                end = offset + len(vectors)
                if end > expected:
                    raise RuntimeError("MTEB yielded more rows than the dataset length")
                out[offset:end] = vectors
                offset = end
            if offset != expected:
                raise RuntimeError(f"MTEB yielded {offset} rows; expected {expected}")
            out.flush()
            return out
        finally:
            self.batch_size = prior

    def encode_queries(self, inputs: Any, **kwargs: Any) -> np.ndarray:
        return self.encode(inputs, prompt_type="query", **kwargs)

    def encode_corpus(self, inputs: Any, **kwargs: Any) -> np.ndarray:
        return self.encode(inputs, prompt_type="document", **kwargs)

    @staticmethod
    def similarity(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        return np.asarray(embeddings1) @ np.asarray(embeddings2).T

    @staticmethod
    def similarity_pairwise(embeddings1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        a = np.asarray(embeddings1)
        b = np.asarray(embeddings2)
        if a.shape != b.shape:
            raise ValueError("pairwise similarity requires matching shapes")
        return np.sum(a * b, axis=-1)

    def release_task_memory(self) -> None:
        for path in self._memmap_paths:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        self._memmap_paths.clear()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _hardware(torch: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import psutil

        vm = psutil.virtual_memory()
        info["ram_total_gib"] = round(vm.total / 1024**3, 2)
        info["ram_available_gib"] = round(vm.available / 1024**3, 2)
    except ImportError:
        pass
    info["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    return info


def run(args: argparse.Namespace) -> int:
    import mteb
    import torch
    from mteb import ResultCache, get_benchmark
    from mteb.models import ModelMeta
    from mteb.types import OutputDType

    if mteb.__version__ != MTEB_VERSION_PIN:
        raise RuntimeError(
            f"This publication run is pinned to mteb=={MTEB_VERSION_PIN}; "
            f"found {mteb.__version__}. Install the pinned version and restart runtime."
        )
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    hardware = _hardware(torch)
    if args.require_a100 and "A100" not in hardware.get("gpu", ""):
        raise RuntimeError(f"A100 required; detected {hardware.get('gpu', 'no CUDA GPU')}")
    if args.min_ram_gib and hardware.get("ram_available_gib", 0) < args.min_ram_gib:
        raise RuntimeError(
            f"Need at least {args.min_ram_gib} GiB available host RAM for the standard "
            f"MindSmallReranking path; currently available: {hardware.get('ram_available_gib')} GiB. "
            "Reconnect with Colab High-RAM and rerun."
        )

    artifact = _resolve_artifact(args.artifact, output / "artifacts")
    model = P1P2Encoder(
        MODEL_NAME,
        MODEL_REVISION,
        artifact_path=artifact,
        device=args.device,
        batch_size=args.batch_size,
        memmap_dir=work / "vectors",
        memmap_threshold=args.memmap_threshold,
    )
    # Metadata used by ResultCache for the publication result tree.
    meta = model.mteb_model_meta
    benchmark = get_benchmark(BENCHMARK_NAME)
    tasks = list(benchmark.tasks)
    if len(tasks) != 41:
        raise RuntimeError(f"Expected 41 benchmark tasks, found {len(tasks)}")

    result_cache = ResultCache(cache_path=output)
    report_path = output / "run_manifest.json"
    manifest = {
        "status": "running",
        "benchmark": BENCHMARK_NAME,
        "mteb_version": mteb.__version__,
        "benchmark_tasks": [task.metadata.name for task in tasks],
        "model_name": MODEL_NAME,
        "model_revision": MODEL_REVISION,
        "runtime_revision": RUNTIME_REVISION,
        "artifact": str(artifact),
        "artifact_sha256": _sha256(artifact),
        "native_active_planes": ["P1", "P2"],
        "native_bits": NATIVE_CODE_BITS,
        "native_bytes": NATIVE_CODE_BYTES,
        "plane_weights": list(ACTIVE_WEIGHTS),
        "mteb_vector_dimension": EMBED_DIM,
        "mteb_vector_dtype": "float32",
        "representation": "[P1, sqrt(2)*P2]/sqrt(3072), cosine-equivalent to [P1,P2,P2]",
        "standard_mteb_evaluate": True,
        "custom_task_scorer": False,
        "custom_mindsmall_aggregation": False,
        "encode_batch_size": args.batch_size,
        "device": str(model.device),
        "hardware": hardware,
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "completed_tasks": [],
        "failed_tasks": [],
    }
    _write_json(report_path, manifest)
    _write_json(output / "model_representation.json", {
        "native_code": {"planes": ["P1", "P2"], "bits": NATIVE_CODE_BITS, "bytes": NATIVE_CODE_BYTES},
        "mteb_output": {"dimension": EMBED_DIM, "dtype": "float32"},
        "geometry": manifest["representation"],
        "note": "P3-P5 are not computed by this runner, exported, or used for similarity.",
    })

    for index, task in enumerate(tasks, 1):
        name = task.metadata.name
        print(f"\n[{index}/{len(tasks)}] {name}", flush=True)
        try:
            result = mteb.evaluate(
                model,
                tasks=[task],
                cache=result_cache,
                overwrite_strategy="only-missing",
                raise_error=True,
                show_progress_bar=True,
                encode_kwargs={"batch_size": args.batch_size},
            )
            if result.exceptions:
                raise RuntimeError(str(result.exceptions))
            if not result.task_results and not result_cache.load_task_result(
                name, meta, raise_if_not_found=False
            ):
                raise RuntimeError("MTEB returned no task result and nothing was cached")
            manifest["completed_tasks"].append(name)
            manifest["last_completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            _write_json(report_path, manifest)
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["failed_tasks"].append({"task": name, "error": repr(exc)})
            _write_json(report_path, manifest)
            raise
        finally:
            model.release_task_memory()

    manifest["status"] = "completed"
    manifest["completed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _write_json(report_path, manifest)
    print(f"\nAll {len(tasks)} official benchmark tasks completed.", flush=True)
    print(f"Publication results: {output / 'results' / 'DanielStrandt__MP-HDC' / MODEL_REVISION}", flush=True)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", required=True, help="Persistent publication folder, e.g. a Google Drive path")
    p.add_argument("--work-dir", default="/content/mp_hdc_mteb_work", help="Fast local scratch (not Drive)")
    p.add_argument("--artifact", help="Optional local .npz; otherwise downloads the pinned public artifact")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--memmap-threshold", type=int, default=100_000)
    p.add_argument("--min-ram-gib", type=float, default=60.0)
    p.add_argument("--require-a100", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))

