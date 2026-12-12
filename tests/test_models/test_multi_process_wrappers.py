"""Starting workers is slow, so the tests share them where possible.

The models are defined at the top level so that the workers can import them, and their outputs only depend on the
content of the inputs.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle  # noqa: S403 -- reads a file written by the test
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import sentence_transformers
import torch
from datasets import Dataset
from packaging.version import Version
from PIL import Image
from torch.utils.data import DataLoader

import mteb
from mteb._create_dataloaders import create_dataloader
from mteb._evaluators.image.imagetext_pairclassification_evaluator import (
    _build_image_dataset,
    _image_collate_fn,
)
from mteb.cache import ResultCache
from mteb.mocks.mock_tasks import (
    MockClassificationTask,
    MockRerankingTask,
    MockRetrievalTask,
)
from mteb.models import (
    CachedEmbeddingWrapper,
    CompressionWrapper,
    CrossEncoderProtocol,
    EncoderProtocol,
    ModelMeta,
    MultiProcessCrossEncoder,
    MultiProcessEncoder,
    SearchProtocol,
    Video2ImagesWrapper,
)
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_implementations.cde_models import CDEWrapper
from mteb.models.model_implementations.chopper_models import ChopperWrapper
from mteb.models.model_implementations.jina_models import JinaRerankerV3Wrapper
from mteb.models.model_implementations.lighton_rerank_models import (
    LightOnListwiseRerankerWrapper,
)
from mteb.models.model_implementations.listconranker import ListConRanker
from mteb.models.model_implementations.random_baseline import NoRerankingBaseline
from mteb.models.model_meta import ScoringFunction
from mteb.models.multi_process_wrappers import (
    _Result,
    _select_gpu,
    _send_result,
)
from mteb.models.search_wrappers import _select_loader_rows

DEVICES = ["cpu", "cpu"]
CALL_KWARGS: dict[str, Any] = dict(
    task_metadata=MockClassificationTask.metadata,
    hf_split="test",
    hf_subset="default",
)


def _features(text: str) -> list[float]:
    return [float(len(text)), float(sum(map(ord, text)) % 97), float(ord(text[0]))]


class Unpicklable:
    def __reduce__(self):
        raise OSError("cannot send this")


class Encoder(AbsEncoder):
    def __init__(self, model_name, revision=None, device="cpu", scale=1, **kwargs: Any):
        self.device = device
        self.load_pid = os.getpid()
        self.model = torch.nn.Linear(3, 3, bias=False, device=device)
        torch.nn.init.eye_(self.model.weight)
        with torch.no_grad():
            self.model.weight.mul_(scale)

    def encode(self, inputs, output="numpy", log=None, **kwargs: Any):
        assert inputs.dataset.features
        if log is not None:
            with Path(log).open("a", encoding="utf-8") as file:
                file.write("chunk\n")
            if "fail" not in inputs.dataset["text"]:
                time.sleep(0.3)
        if output == "unpicklable":
            return np.array([Unpicklable()] * len(inputs.dataset), dtype=object)
        if output == "start_method":
            return np.array([mp.get_start_method()] * len(inputs.dataset))
        if output == "load_pid":
            return np.full(len(inputs.dataset), self.load_pid)
        rows = []
        for batch in inputs:
            if "image" in batch:
                rows += [image.getpixel((0, 0)) for image in batch["image"]]
                continue
            rows += [_features(text) for text in batch["text"]]
            if "fail" in batch["text"]:
                raise ValueError("cannot encode this")
            if "exit" in batch["text"]:
                os._exit(3)
        features = torch.tensor(rows, dtype=torch.float32).reshape(-1, 3)
        embeddings = self.model(features.to(self.device))
        if output == "bf16":
            return embeddings.to(torch.bfloat16)
        if output == "sparse":
            return embeddings.to_sparse()
        return embeddings.detach().numpy()


class CustomSimilarityEncoder(Encoder):
    def similarity(self, embeddings1, embeddings2):
        return torch.as_tensor(embeddings1) @ torch.as_tensor(embeddings2).T + 7


class SearchEncoder(Encoder):
    def index(self, *args: Any, **kwargs: Any): ...

    def search(self, *args: Any, **kwargs: Any): ...


class OptedOutEncoder(Encoder):
    supports_multi_process = False


class DenseModeEncoder(Encoder):
    """Changes its metadata when it is loaded, like NeoMME in its dense mode."""

    @property
    def mteb_model_meta(self) -> ModelMeta | None:
        return self._meta

    @mteb_model_meta.setter
    def mteb_model_meta(self, meta: ModelMeta | None) -> None:
        self._meta = meta and meta.model_copy(update={"model_type": ["dense"]})


class Reranker:
    """Scores each pair on its own, and returns a list."""

    mteb_model_meta = None

    def __init__(self, model_name="", revision=None, device=None, **kwargs: Any): ...

    def predict(self, inputs1, inputs2, **kwargs: Any):
        queries = [text for batch in inputs1 for text in batch["text"]]
        documents = [text for batch in inputs2 for text in batch["text"]]
        return [
            _features(query)[1] + 1e3 * _features(document)[1]
            for query, document in zip(queries, documents, strict=True)
        ]


def local_class_loader(model_name, revision=None, **kwargs: Any):
    class LocalEncoder(Encoder): ...

    return LocalEncoder(model_name, revision, **kwargs)


def worker_only_reranker_loader(model_name, revision=None, **kwargs: Any):
    assert mp.parent_process() is not None
    return Reranker(model_name, revision, **kwargs)


def nested_opted_out_loader(
    model_name, revision=None, container="video", **kwargs: Any
):
    inner = OptedOutEncoder(model_name, revision, **kwargs)
    if container == "video":
        inner.mteb_model_meta = _meta(OptedOutEncoder, modalities=["text", "image"])
        return Video2ImagesWrapper(inner)
    ensemble = Encoder(model_name, revision, **kwargs)
    ensemble.encoders = {"models": [inner]} if container == "dict" else {inner}
    return ensemble


def failing_loader(model_name, revision=None, **kwargs: Any):
    if mp.parent_process() is not None:
        raise OSError("no weights here")
    return Encoder(model_name, revision, **kwargs)


def _meta(loader, **overwrites: Any) -> ModelMeta:
    return ModelMeta.create_empty(
        overwrites={
            "name": "mock/multi-process",
            "revision": "1",
            "loader": loader,
            "similarity_fn_name": ScoringFunction.DOT_PRODUCT,
            **overwrites,
        }
    )


def _texts(n: int) -> list[str]:
    return [f"{chr(97 + i % 26)} text {i * i}" for i in range(n)]


def _loader(texts: list[str], batch_size: int = 2, **kwargs: Any) -> DataLoader:
    return create_dataloader(
        Dataset.from_dict({"text": texts}),
        task_metadata=MockClassificationTask.metadata,
        batch_size=batch_size,
        **kwargs,
    )


@pytest.fixture(scope="module")
def encoder():
    # the class of this model is local, so it can only be loaded by the workers themselves
    with MultiProcessEncoder(_meta(local_class_loader), DEVICES) as model:
        yield model


@pytest.mark.parametrize("n", [0, 1, 203])
@pytest.mark.parametrize("output", ["numpy", "bf16", "sparse"])
def test_encode(encoder, n: int, output: str):
    kwargs = {**CALL_KWARGS, "output": output}
    expected = Encoder("").encode(_loader(_texts(n)), **kwargs)
    actual = encoder.encode(_loader(_texts(n)), **kwargs)
    assert type(actual) is type(expected)
    assert actual.dtype == expected.dtype
    if output == "sparse":
        assert actual.is_sparse
        actual, expected = actual.to_dense(), expected.to_dense()
    assert (actual == expected).all()
    assert actual.shape == expected.shape


@pytest.mark.parametrize("custom_dataset", [True, False])
def test_encode_images(encoder, custom_dataset: bool):
    images = [Image.new("RGB", (2, 2), (i, 2 * i, 3 * i)) for i in range(23)]
    dataset: Any = (
        _build_image_dataset(images)
        if custom_dataset
        else Dataset.from_dict({"image": images})
    )
    loader = DataLoader(dataset, batch_size=3, collate_fn=_image_collate_fn)
    actual = encoder.encode(loader, **CALL_KWARGS)
    np.testing.assert_array_equal(actual, [[i, 2 * i, 3 * i] for i in range(23)])


def test_workers_can_start_dataloader_processes(encoder):
    texts = _texts(4)
    # spawn would be inherited from the worker
    methods = encoder.encode(_loader(texts), output="start_method", **CALL_KWARGS)
    assert set(methods) == {mp.get_start_method()}
    actual = encoder.encode(_loader(texts, num_proc=2), **CALL_KWARGS)
    np.testing.assert_array_equal(actual, [_features(text) for text in texts])


def test_errors_do_not_affect_later_calls(encoder):
    with pytest.raises(RuntimeError, match="cannot encode this"):
        encoder.encode(_loader([*_texts(30), "fail", *_texts(30)]), **CALL_KWARGS)
    with pytest.raises(RuntimeError, match="cannot send this"):
        encoder.encode(_loader(_texts(4)), output="unpicklable", **CALL_KWARGS)
    unpicklable = _loader(_texts(4))
    unpicklable.collate_fn = lambda batch: batch
    with pytest.raises(Exception, match="local object"):
        encoder.encode(unpicklable, **CALL_KWARGS)
    with pytest.raises(ValueError, match="CompressionWrapper"):
        encoder.encode(_loader(_texts(4)), precision="int8", **CALL_KWARGS)

    assert not list(Path(encoder._pool.folder.name).iterdir())
    texts = _texts(30)
    actual = encoder.encode(_loader(texts), **CALL_KWARGS)
    np.testing.assert_array_equal(actual, [_features(text) for text in texts])


def test_remaining_chunks_are_skipped_after_an_error(encoder, tmp_path: Path):
    log = tmp_path / "log"
    texts = ["fail", *_texts(39)]
    with pytest.raises(RuntimeError, match="cannot encode this"):
        encoder.encode(_loader(texts, 1), log=log, **CALL_KWARGS)
    assert len(log.read_text(encoding="utf-8").splitlines()) < 10
    assert len(encoder.encode(_loader(_texts(4)), **CALL_KWARGS)) == 4


def test_workers_load_the_model_themselves(encoder):
    pids = encoder.encode(_loader(_texts(40)), output="load_pid", **CALL_KWARGS)
    assert os.getpid() not in pids


@pytest.mark.parametrize("task", [MockClassificationTask, MockRetrievalTask])
def test_evaluate(encoder, task, tmp_path: Path):
    paths, scores = [], []
    for name, model in [
        ("single", _meta(Encoder).load_model(device="cpu")),
        ("multi", encoder),
    ]:
        result = mteb.evaluate(
            model,
            task(),
            cache=ResultCache(tmp_path / name),
            encode_kwargs={"batch_size": 1},
            co2_tracker=False,
        )
        scores.append(result.task_results[0].get_score())
        root = tmp_path / name
        paths.append(sorted(p.relative_to(root) for p in root.rglob("*.json*")))
    assert scores[0] == pytest.approx(scores[1])
    assert paths[0] == paths[1]


def test_load_kwargs_and_custom_similarity():
    meta = _meta(CustomSimilarityEncoder)
    source = meta.load_model(device="cpu", scale=2)
    texts = _texts(20)
    expected = source.encode(_loader(texts), **CALL_KWARGS)
    with MultiProcessEncoder(meta, DEVICES, scale=2) as model:
        assert model.mteb_model_meta.experiment_kwargs == {"scale": 2}
        actual = model.encode(_loader(texts), **CALL_KWARGS)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(
            model.similarity(actual, actual), source.similarity(expected, expected)
        )


def test_custom_similarity_with_metadata():
    model = MultiProcessEncoder(_meta(CustomSimilarityEncoder), DEVICES)
    embeddings = torch.rand(5, 3)
    expected = CustomSimilarityEncoder("").similarity(embeddings, embeddings)
    assert torch.equal(model.similarity(embeddings, embeddings), expected)


def test_only_the_id_of_a_result_is_sent(tmp_path: Path):
    sent = []

    class Results:
        put = sent.append

    _send_result(tmp_path, Results, 3, _Result(np.zeros(100_000)))
    assert sent == [3]
    assert (tmp_path / "result-3.pkl").stat().st_size > 100_000
    _send_result(tmp_path, Results, 4, _Result(Unpicklable()))
    assert sent == [3, 4]
    result = pickle.loads((tmp_path / "result-4.pkl").read_bytes())  # noqa: S301
    assert result.output is None
    assert "cannot send this" in result.error


def test_loader_that_cannot_be_pickled():
    def local_loader(model_name, revision=None, **kwargs: Any):
        return Encoder(model_name, revision, **kwargs)

    model = MultiProcessEncoder(_meta(local_loader), ["cpu"])
    with pytest.raises(Exception, match="local object"):
        model.start()
    with pytest.raises(RuntimeError, match="not running"):
        model.encode(_loader(_texts(3)), **CALL_KWARGS)


@pytest.mark.parametrize(
    ("visible", "device", "expected"),
    [
        (None, "cuda", "0"),
        (None, "cuda:1", "1"),
        ("3,1", "cuda:0", "3"),
        ("GPU-a,MIG-b", "cuda:1", "MIG-b"),
    ],
)
def test_select_gpu(
    monkeypatch: pytest.MonkeyPatch, visible: str | None, device: str, expected: str
):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)

    def start_process() -> None:
        with _select_gpu(device) as worker_device:
            assert worker_device == "cuda:0"
            assert os.environ["CUDA_VISIBLE_DEVICES"] == expected
            raise OSError("could not start")

    with pytest.raises(OSError, match="could not start"):
        start_process()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible
    with _select_gpu("cpu") as worker_device:
        assert worker_device == "cpu"
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible


@pytest.mark.parametrize("visible", [None, "1"])
def test_unavailable_gpu(monkeypatch: pytest.MonkeyPatch, visible: str | None):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if visible is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    with (
        pytest.raises(
            ValueError,
            match="cuda:1 is not available, as the number of visible GPUs is 1",
        ),
        _select_gpu("cuda:1"),
    ):
        pass
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == visible


@pytest.mark.skipif(
    Version(sentence_transformers.__version__).release < (3, 2, 0),
    reason="sentence-transformers >= 3.2.0 is required for StaticEmbedding",
)
def test_sentence_transformer():
    meta = mteb.get_model_meta(
        "sentence-transformers/static-similarity-mrl-multilingual-v1"
    )
    source = meta.load_model(device="cpu")
    texts = _texts(20)
    expected = source.encode(_loader(texts), **CALL_KWARGS)
    # a single worker, as each process needs its own copy of the model (400 MB)
    with MultiProcessEncoder(meta, ["cpu"]) as model:
        actual = model.encode(_loader(texts), **CALL_KWARGS)
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        for method in ("similarity", "similarity_pairwise"):
            np.testing.assert_allclose(
                getattr(model, method)(expected, expected),
                getattr(source, method)(expected, expected),
                atol=1e-5,
            )


def test_cross_encoder():
    # rows are repeated and out of order, as for reranking
    query_rows = [0] * 5 + [1] * 3 + [0] * 2 + [2] * 9 + [3] + [4] * 7
    document_rows = [(7 * i) % 13 for i in range(len(query_rows))]

    def inputs() -> tuple[DataLoader, DataLoader]:
        return (
            _select_loader_rows(_loader(_texts(5), 1), query_rows),
            _select_loader_rows(_loader(_texts(13), 1), document_rows),
        )

    # cross-encoders are only loaded by the workers
    meta = _meta(worker_only_reranker_loader)
    with MultiProcessCrossEncoder(meta, DEVICES, option=1) as model:
        assert model.mteb_model_meta.experiment_kwargs == {"option": 1}
        actual = model.predict(*inputs(), **CALL_KWARGS)
        np.testing.assert_array_equal(actual, Reranker().predict(*inputs()))
        with pytest.raises(ValueError, match="same length"):
            model.predict(_loader(_texts(3)), _loader(_texts(4)), **CALL_KWARGS)
        mteb.evaluate(model, MockRerankingTask(), cache=None, co2_tracker=False)


@pytest.mark.parametrize(
    ("wrapper", "loader", "match"),
    [
        (MultiProcessEncoder, failing_loader, "no weights here"),
        (MultiProcessCrossEncoder, Encoder, "CrossEncoderProtocol"),
    ],
)
def test_errors_while_loading(wrapper, loader, match: str):
    model = wrapper(_meta(loader), ["cpu"])
    with pytest.raises(RuntimeError, match=match):
        model.start()
    with pytest.raises(RuntimeError, match="not running"):
        model._run("encode", [_loader(_texts(3))])


@pytest.mark.parametrize(
    ("loader", "match"),
    [
        (SearchEncoder, "SearchProtocol"),
        (OptedOutEncoder, "does not support"),
        (Reranker, "must implement EncoderProtocol"),
    ],
)
def test_unsupported_models(loader, match: str):
    with pytest.raises(TypeError, match=match):
        MultiProcessEncoder(_meta(loader), ["cpu"])


@pytest.mark.parametrize("container", ["video", "dict", "set"])
def test_wrapped_models_are_checked(container: str):
    with pytest.raises(TypeError, match="OptedOutEncoder does not support"):
        MultiProcessEncoder(
            _meta(nested_opted_out_loader), ["cpu"], container=container
        )


def test_late_interaction_models_are_rejected():
    with pytest.raises(TypeError, match="Late-interaction"):
        MultiProcessEncoder(_meta(Encoder, model_type=["late-interaction"]), ["cpu"])
    # checked for the loaded model, whose metadata can differ
    MultiProcessEncoder(_meta(DenseModeEncoder, model_type=["late-interaction"]))


def test_interrupted_and_dead_workers(monkeypatch: pytest.MonkeyPatch):
    with MultiProcessEncoder(_meta(Encoder), ["cpu"]) as model:
        assert model.start() is model
        put = model._pool.tasks.put
        n_tasks = 0

        def interrupted_put(task):
            nonlocal n_tasks
            n_tasks += 1
            if n_tasks > 1:
                raise KeyboardInterrupt
            put(task)

        monkeypatch.setattr(model._pool.tasks, "put", interrupted_put)
        with pytest.raises(KeyboardInterrupt):
            model.encode(_loader(_texts(40)), **CALL_KWARGS)
        with pytest.raises(RuntimeError, match="not running"):
            model.encode(_loader(_texts(3)), **CALL_KWARGS)

        model.start()
        assert len(model.encode(_loader(_texts(3)), **CALL_KWARGS)) == 3
        with pytest.raises(RuntimeError, match=r"exit codes \[3\]"):
            model.encode(_loader(["exit"]), **CALL_KWARGS)
        with pytest.raises(RuntimeError, match="not running"):
            model.encode(_loader(_texts(3)), **CALL_KWARGS)


@pytest.mark.parametrize(
    "ending",
    [
        "",
        pytest.param(
            "os.kill(os.getpid(), signal.SIGKILL)",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="Windows has no SIGKILL"
            ),
        ),
    ],
)
def test_workers_stop_with_the_parent(tmp_path: Path, ending: str):
    script = tmp_path / "script.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import os, signal
            import mteb
            from mteb.models import MultiProcessEncoder

            if __name__ == "__main__":
                meta = mteb.get_model_meta("mteb/baseline-random-encoder")
                model = MultiProcessEncoder(meta, ["cpu"]).start()
                {ending}
            """
        ),
        encoding="utf-8",
    )
    # the worker inherits stdout, so this also waits until it has stopped
    result = subprocess.run(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        timeout=180,
        check=False,
    )
    assert result.returncode == (-9 if ending else 0)


def test_unsupported_wrappers_and_arguments():
    for cls in (
        CDEWrapper,
        ChopperWrapper,
        JinaRerankerV3Wrapper,
        LightOnListwiseRerankerWrapper,
        ListConRanker,
        NoRerankingBaseline,
    ):
        assert not cls.supports_multi_process
    assert not CachedEmbeddingWrapper.supports_multi_process
    assert not CompressionWrapper.supports_multi_process
    with pytest.raises(TypeError, match="Pass the metadata"):
        MultiProcessEncoder(Encoder(""))
    with pytest.raises(ValueError, match="Use `devices`"):
        MultiProcessEncoder(_meta(Encoder), device="cpu")
    with pytest.raises(TypeError, match="must be a list"):
        MultiProcessEncoder(_meta(Encoder), "cpu")
    with pytest.raises(ValueError, match="specify `devices`"):
        MultiProcessEncoder(_meta(Encoder), []).start()


def test_protocols():
    encoder = MultiProcessEncoder(_meta(Encoder), DEVICES)
    assert isinstance(encoder, EncoderProtocol)
    assert not isinstance(encoder, (CrossEncoderProtocol, SearchProtocol))
    cross_encoder = MultiProcessCrossEncoder(_meta(Reranker), DEVICES)
    assert isinstance(cross_encoder, CrossEncoderProtocol)
    assert not isinstance(cross_encoder, (EncoderProtocol, SearchProtocol))


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two GPUs")
def test_two_gpus():
    meta = _meta(Encoder)
    texts = _texts(200)
    with MultiProcessEncoder(meta, ["cuda:0", "cuda:1"]) as model:
        actual = model.encode(_loader(texts), output="bf16", **CALL_KWARGS)
    expected = meta.load_model(device="cpu").encode(
        _loader(texts), output="bf16", **CALL_KWARGS
    )
    assert torch.equal(actual, expected)
