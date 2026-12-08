from __future__ import annotations

import atexit
import inspect
import logging
import math
import multiprocessing as mp
import os
import pickle  # noqa: S403 -- only used for data exchanged between our own processes
import queue
import tempfile
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from tqdm.auto import tqdm

from .model_meta import ModelMeta
from .models_protocols import CrossEncoderProtocol, EncoderProtocol, SearchProtocol
from .search_wrappers import _select_loader_rows

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from multiprocessing.context import SpawnProcess
    from multiprocessing.process import BaseProcess
    from multiprocessing.queues import Queue
    from types import TracebackType
    from typing import Self, TypeAlias

    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType

    from .models_protocols import MTEBModels

    _Model: TypeAlias = EncoderProtocol | CrossEncoderProtocol
    _Rows: TypeAlias = tuple[int, int]

_POLL_INTERVAL = 1.0


class _Call(NamedTuple):
    """A call to a method of the model, which is saved to a file."""

    method: str
    loaders: list[DataLoader[BatchedInput]]
    kwargs: dict[str, Any]


class _Task(NamedTuple):
    """Run the call in a file for some rows of its dataloaders."""

    result_id: int
    call_path: Path
    rows: _Rows


class _Result(NamedTuple):
    """An output, the metadata of the model once it is loaded, or the traceback of an error."""

    output: Array | ModelMeta | None = None
    error: str | None = None


class _Pool(NamedTuple):
    """The running workers, and what is used to communicate with them."""

    processes: list[SpawnProcess]
    tasks: Queue[_Task]
    results: Queue[int]
    folder: tempfile.TemporaryDirectory[str]


def _reachable_objects(model: object) -> list[object]:
    """Get the model and every object reachable through its attributes, as wrapped models can be stored under any name.

    Tensors, classes, modules, metadata and loggers are skipped, as they contain no models.
    """
    import torch

    skipped = (type, ModuleType, ModelMeta, logging.Logger, torch.Tensor)
    objects: list[object] = []
    remaining, seen = [model], set()
    while remaining:
        obj = remaining.pop()
        if id(obj) in seen or isinstance(obj, skipped):
            continue
        seen.add(id(obj))
        if isinstance(obj, dict):
            remaining.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            remaining.extend(obj)
        elif hasattr(obj, "__dict__"):
            objects.append(obj)
            remaining.append(vars(obj))
    return objects


def _validate_model(model: MTEBModels, protocol: type[_Model]) -> None:
    for part in _reachable_objects(model):
        # avoids `__getattr__`, which can have side effects
        if inspect.getattr_static(part, "supports_multi_process", True) is False:
            raise TypeError(
                f"{type(part).__name__} does not support multi-process inference."
            )
    if isinstance(model, SearchProtocol):
        raise TypeError(
            f"{type(model).__name__} implements SearchProtocol, and its own search is not supported."
        )
    if not isinstance(model, protocol):
        raise TypeError(f"{type(model).__name__} must implement {protocol.__name__}.")
    # the loaded model, as its metadata can differ (e.g. NeoMME in its dense mode)
    meta = cast("ModelMeta | None", model.mteb_model_meta)
    if meta is not None and "late-interaction" in meta.model_type:
        raise TypeError(
            "Late-interaction models are not supported, as the size of their embeddings differs between chunks."
        )


@contextmanager
def _select_gpu(device: str) -> Iterator[str]:
    """Only show the given GPU to processes started in this context, and yield its name in them.

    Done before starting a worker, as importing the main module in it can already initialize CUDA.
    """
    import torch

    if not device.startswith("cuda"):
        yield device
        return
    index = torch.device(device).index or 0
    # the worker would otherwise see no GPU, and might silently use the CPU
    if index >= (n_gpus := torch.cuda.device_count()):
        raise ValueError(
            f"{device} is not available, as the number of visible GPUs is {n_gpus}."
        )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = (
        str(index) if visible is None else visible.split(",")[index]
    )
    try:
        yield "cuda:0"
    finally:
        if visible is None:
            del os.environ["CUDA_VISIBLE_DEVICES"]
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible


def _run_call(model: _Model, call: _Call, rows: _Rows) -> Array:
    import torch

    loaders = [
        _select_loader_rows(loader, list(range(*rows))) for loader in call.loaders
    ]
    output = getattr(model, call.method)(*loaders, **call.kwargs)
    if isinstance(output, torch.Tensor):
        # a slice would be pickled with the whole tensor
        return output.detach().cpu().clone()
    return np.asarray(output)


def _send_result(
    folder: Path, results: Queue[int], result_id: int, result: _Result
) -> None:
    """Write a result to a file and send its id. A result that can't be pickled is replaced by the error.

    Sending the result itself could hang the parent if the worker dies while sending it.
    """
    try:
        data = pickle.dumps(result)
    except Exception:
        data = pickle.dumps(_Result(error=traceback.format_exc()))
    (folder / f"result-{result_id}.pkl").write_bytes(data)
    results.put(result_id)


def _worker(
    worker_id: int,
    device: str,
    protocol: type[_Model],
    meta: ModelMeta,
    load_kwargs: dict[str, Any],
    folder: Path,
    tasks: Queue[_Task],
    results: Queue[int],
) -> None:
    """Load the model and run tasks until the process is terminated, or the parent process is gone."""
    parent = cast("BaseProcess", mp.parent_process())
    # restores the inherited `spawn`, which is slow for the dataloader processes of each chunk
    mp.set_start_method(None, force=True)
    try:
        # loaded on the worker's device, as e.g. the dtype can depend on it
        model = cast("_Model", meta.load_model(device=device, **load_kwargs))
        _validate_model(model, protocol)
        result = _Result(model.mteb_model_meta)
    except Exception:
        result = _Result(error=traceback.format_exc())
    _send_result(folder, results, worker_id, result)
    if result.error is not None:
        parent.join()  # wait to be killed, as the parent would otherwise report that this process died
        return

    call_path, call = None, None
    while parent.is_alive():
        try:
            task = tasks.get(timeout=_POLL_INTERVAL)
        except queue.Empty:
            call_path, call = None, None  # frees the inputs while idle
            continue
        try:
            if task.call_path.with_suffix(".error").exists():
                raise RuntimeError("Skipped, as there was an error in another chunk.")
            if task.call_path != call_path:
                call = None  # frees the previous call first
                with task.call_path.open("rb") as file:
                    call = cast("_Call", pickle.load(file))  # noqa: S301 -- written by the parent process
                call_path = task.call_path
            result = _Result(_run_call(model, cast("_Call", call), task.rows))
        except Exception:
            result = _Result(error=traceback.format_exc())
        # if this fails (e.g. no disk space), the process dies, which the parent detects
        _send_result(folder, results, task.result_id, result)
    # skips sending queued results, as no one receives them
    os._exit(1)


def _get_result(pool: _Pool) -> tuple[int, _Result]:
    """Wait for a result of any of the workers."""
    while True:
        # checked before waiting, as a worker can exit right after its last result
        dead = [p for p in pool.processes if not p.is_alive()]
        try:
            result_id = pool.results.get(timeout=_POLL_INTERVAL)
            break
        except queue.Empty:
            if dead:
                raise RuntimeError(
                    f"Worker processes died with exit codes {[p.exitcode for p in dead]}. They may have run out of "
                    "memory, or the script has no `if __name__ == '__main__':` block."
                ) from None
    path = Path(pool.folder.name) / f"result-{result_id}.pkl"
    result = cast("_Result", pickle.loads(path.read_bytes()))  # noqa: S301 -- written by a worker
    path.unlink()
    return result_id, result


class _MultiProcessModel:
    """Runs a copy of a model in one process per device. Subclasses define the methods, which determine the model type."""

    _protocol: type[_Model]
    _model: EncoderProtocol
    mteb_model_meta: ModelMeta

    def __init__(
        self,
        model: ModelMeta,
        devices: Sequence[str] | None = None,
        **load_kwargs: Any,
    ) -> None:
        """Configure the model. The workers are started by `start`, or by using the model as a context manager.

        Args:
            model: The metadata of the model, which each worker uses to load the model on its device. Encoders also
                load the model on the CPU, to compute the similarity.
            devices: Device of each worker, e.g. `["cuda:0", "cuda:1"]`. Defaults to all CUDA devices.
            **load_kwargs: Arguments for `ModelMeta.load_model`, other than `device`.
        """
        if not isinstance(model, ModelMeta):
            raise TypeError(
                f"Pass the metadata of the model, e.g. `mteb.get_model_meta(...)`, rather than a {type(model).__name__}. "
                "Arguments for its loader can be passed as keyword arguments."
            )
        if "device" in load_kwargs:
            raise ValueError("Use `devices` instead of `device`.")
        if isinstance(devices, str):
            raise TypeError(f"`devices` must be a list, e.g. `[{devices!r}]`.")

        self._meta = model
        self._load_kwargs = load_kwargs
        # replaced by the loaded model's metadata, as load_kwargs can change it
        self.mteb_model_meta = model
        # Encoders are also loaded here to compute the similarity. Cross-encoders are only loaded by the workers, as
        # some of their loaders ignore the device and would put a copy on the first GPU.
        if self._protocol is EncoderProtocol:
            encoder = model.load_model(device="cpu", **load_kwargs)
            _validate_model(encoder, self._protocol)
            self._model = cast("EncoderProtocol", encoder)
            self.mteb_model_meta = encoder.mteb_model_meta or model
        self._devices = devices
        self._pool: _Pool | None = None
        self._n_calls = 0

    def start(self) -> Self:
        """Start the workers and wait until they have loaded the model. Does nothing if they are already running."""
        if self._pool is not None:
            return self
        import torch

        devices = self._devices
        if devices is None:
            devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if not devices:
            raise ValueError("No CUDA devices found, specify `devices` instead.")

        context = mp.get_context("spawn")
        pool = _Pool(
            processes=[],
            tasks=context.Queue(),
            results=context.Queue(),
            folder=tempfile.TemporaryDirectory(prefix="mteb-"),
        )
        self._pool = pool
        # Workers aren't daemons, as these can't start dataloader processes, so they are stopped at exit.
        atexit.register(self.close)
        try:
            for worker_id, device in enumerate(devices):
                with _select_gpu(device) as worker_device:
                    process = context.Process(
                        target=_worker,
                        args=(
                            worker_id,
                            worker_device,
                            self._protocol,
                            self._meta,
                            self._load_kwargs,
                            Path(pool.folder.name),
                            pool.tasks,
                            pool.results,
                        ),
                    )
                    process.start()
                pool.processes.append(process)
            meta = self._collect(pool, len(devices))[0]
        except BaseException:
            self.close()
            raise
        if isinstance(meta, ModelMeta):
            self.mteb_model_meta = meta
        return self

    def close(self) -> None:
        """Stop the workers. Does nothing if they are not running."""
        atexit.unregister(self.close)
        if self._pool is None:
            return
        for process in self._pool.processes:
            process.kill()
        for process in self._pool.processes:
            process.join()
        self._pool.tasks.cancel_join_thread()
        self._pool.folder.cleanup()
        self._pool = None

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        exc_traceback: TracebackType | None,
    ) -> None:
        self.close()

    def _run(
        self,
        method: str,
        loaders: list[DataLoader[BatchedInput]],
        **kwargs: Any,
    ) -> Array:
        """Call a method of the model for chunks of the dataloaders, and concatenate the outputs."""
        import torch

        pool = self._pool
        if pool is None:
            raise RuntimeError(
                "The workers are not running, use `with ... as model:` or `model.start()`."
            )
        n_workers = len(pool.processes)
        n_rows = len(loaders[0].dataset)  # type: ignore[arg-type]
        batch_size = loaders[0].batch_size or 1
        # small chunks balance the load, large ones allow sorting the inputs by length
        chunk_size = min(math.ceil(n_rows / n_workers / 10), 5000)
        chunk_size = max(1, math.ceil(chunk_size / batch_size)) * batch_size
        # one empty chunk if there are no rows, so that the model returns an empty output of the right shape
        chunks = [
            (start, min(start + chunk_size, n_rows))
            for start in range(0, n_rows, chunk_size)
        ] or [(0, 0)]

        # saved once, rather than sent with each chunk
        self._n_calls += 1
        path = Path(pool.folder.name) / f"{self._n_calls}.pkl"
        call = _Call(method, loaders, {**kwargs, "show_progress_bar": False})
        try:
            with path.open("wb") as file:
                pickle.dump(call, file)
            outputs = self._collect(
                pool,
                len(chunks),
                [_Task(result_id, path, rows) for result_id, rows in enumerate(chunks)],
                show_progress_bar=kwargs.get("show_progress_bar", True),
            )
        finally:
            path.unlink(missing_ok=True)
            path.with_suffix(".error").unlink(missing_ok=True)
        if isinstance(outputs[0], torch.Tensor):
            return torch.cat(cast("list[torch.Tensor]", outputs))
        return np.concatenate(cast("list[np.ndarray]", outputs))

    def _collect(
        self,
        pool: _Pool,
        n_results: int,
        tasks: Sequence[_Task] = (),
        *,
        show_progress_bar: bool = False,
    ) -> list[Array | ModelMeta | None]:
        """Submit the tasks and wait for all their results. Remaining tasks are skipped after an error.

        The workers are stopped if this is interrupted.

        Returns:
            The outputs, ordered by the id of their result.
        """
        outputs: list[Array | ModelMeta | None] = [None] * n_results
        error: str | None = None
        try:
            for task in tasks:
                pool.tasks.put(task)
            for _ in tqdm(
                range(n_results), desc="Chunks", disable=not show_progress_bar
            ):
                result_id, result = _get_result(pool)
                outputs[result_id] = result.output
                if result.error is not None and error is None:
                    error = result.error
                    if tasks:
                        tasks[0].call_path.with_suffix(".error").touch()
        except BaseException:
            self.close()
            raise
        if error is not None:
            raise RuntimeError(f"Error in a worker process:\n{error}")
        return outputs


class MultiProcessEncoder(_MultiProcessModel):
    """Encodes inputs on several devices, using a copy of the model on each of them.

    Scripts must use this within an `if __name__ == "__main__":` block. To cache or compress embeddings, use the
    respective wrapper around this one.

    Late-interaction models and models with their own search are not supported. Models for which an embedding depends
    on other inputs must set `supports_multi_process = False`, as splitting the inputs would change the embeddings.

    Examples:
        >>> import mteb
        >>> from mteb.models import MultiProcessEncoder
        >>>
        >>> if __name__ == "__main__":
        ...     meta = mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2")
        ...     task = mteb.get_task("NanoArguAnaRetrieval")
        ...     with MultiProcessEncoder(meta, devices=["cuda:0", "cuda:1"]) as model:
        ...         mteb.evaluate(model, task)
    """

    _protocol = EncoderProtocol

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        """Encode the inputs using all workers. See `EncoderProtocol.encode` for the arguments."""
        if kwargs.get("precision") in {"int8", "uint8"}:
            raise ValueError(
                "The precisions int8 and uint8 depend on all embeddings, which are split over the workers. Use a "
                "CompressionWrapper around the MultiProcessEncoder instead."
            )
        return self._run(
            "encode",
            [inputs],
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute the similarity of all pairs in the main process."""
        return self._model.similarity(embeddings1, embeddings2)

    def similarity_pairwise(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute the similarity of corresponding pairs in the main process."""
        return self._model.similarity_pairwise(embeddings1, embeddings2)


class MultiProcessCrossEncoder(_MultiProcessModel):
    """Scores pairs on several devices, using a copy of the model on each of them.

    The pairs are split over the workers, so listwise rerankers, which score the documents of a query jointly, are not
    supported. See `MultiProcessEncoder` for an example and the requirements.
    """

    _protocol = CrossEncoderProtocol

    def predict(
        self,
        inputs1: DataLoader[BatchedInput],
        inputs2: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        """Score the pairs using all workers. See `CrossEncoderProtocol.predict` for the arguments."""
        if len(inputs1.dataset) != len(inputs2.dataset):  # type: ignore[arg-type]
            raise ValueError("Both inputs must have the same length.")
        return self._run(
            "predict",
            [inputs1, inputs2],
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )
