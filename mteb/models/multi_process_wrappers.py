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

logger = logging.getLogger(__name__)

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


def _get_parts(model: object) -> list[object]:
    """Get a model and all objects that it contains, e.g. wrapped models, including those in lists and dictionaries."""
    import torch

    skipped = (type, ModuleType, ModelMeta, logging.Logger, torch.Tensor)
    parts: list[object] = []
    remaining, seen = [model], set()
    while remaining:
        part = remaining.pop()
        if id(part) in seen or isinstance(part, skipped):
            continue
        seen.add(id(part))
        if isinstance(part, dict):
            remaining.extend(part.values())
        elif isinstance(part, (list, tuple)):
            remaining.extend(part)
        elif hasattr(part, "__dict__"):
            parts.append(part)
            remaining.append(vars(part))
    return parts


def _move_model(model: object, device: str) -> None:
    """Move a model in-place, including the devices that are stored to move the inputs or the model itself."""
    import torch

    for part in _get_parts(model):
        if isinstance(part, torch.nn.Module):
            part.to(device)
        attributes = vars(part)
        # `_target_device` is used by sentence-transformers < 3.4, and `target_devices` by FlagEmbedding
        for name in ("device", "_target_device"):
            if isinstance(attributes.get(name), torch.device):
                attributes[name] = torch.device(device)
            elif isinstance(attributes.get(name), (str, int)):
                attributes[name] = device
        if isinstance(attributes.get("target_devices"), list):
            attributes["target_devices"] = [device]


def _validate_model(model: MTEBModels, protocol: type[_Model]) -> None:
    for part in _get_parts(model):
        # does not call `__getattr__`, which can have side effects
        if inspect.getattr_static(part, "supports_multi_process", True) is False:
            raise TypeError(
                f"{type(part).__name__} does not support multi-process inference."
            )
    if isinstance(model, SearchProtocol) or not isinstance(model, protocol):
        raise TypeError(
            f"{type(model).__name__} must implement {protocol.__name__}, and not SearchProtocol."
        )
    # checked for the loaded model, as some models also have a dense mode
    meta = cast("ModelMeta | None", model.mteb_model_meta)
    if meta is not None and "late-interaction" in meta.model_type:
        raise TypeError(
            "Late-interaction models are not supported, as the size of their embeddings differs between chunks."
        )


@contextmanager
def _select_gpu(device: str) -> Iterator[str]:
    """Hide the other GPUs from processes started in this context, and yield the name of the device in them.

    Some models use all GPUs (e.g. `DataParallel`). This can't be done by the worker itself, as
    importing the main module can already initialize CUDA (e.g. `torch.cuda.is_available()`).
    """
    import torch

    if not device.startswith("cuda"):
        yield device
        return
    index = torch.device(device).index or 0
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


def _split_rows(
    n_rows: int, chunk_size: int, queries: Sequence[str] | None = None
) -> list[_Rows]:
    """Split rows into consecutive chunks of at least `chunk_size` rows, except for the last one.

    Listwise rerankers score the documents of a query jointly, and group either all or only consecutive rows with the
    same query. If `queries` is given, rows are only split where no query occurs on both sides, which preserves both.

    Returns:
        The start and end of each chunk. This is a single empty chunk if there are no rows.
    """
    last_row = {query: row for row, query in enumerate(queries or [])}
    chunks: list[_Rows] = []
    start = group_end = 0
    for row in range(n_rows):
        group_end = max(group_end, last_row[queries[row]] if queries else row)
        if row == group_end and row + 1 - start >= chunk_size:
            chunks.append((start, row + 1))
            start = row + 1
    if start < n_rows or not chunks:
        chunks.append((start, n_rows))
    return chunks


def _load_model(device: str, model_path: Path) -> _Model:
    """Load the model in a worker."""
    import torch
    from transformers.dynamic_module_utils import init_hf_modules

    init_hf_modules()  # type: ignore[no-untyped-call]  # makes `trust_remote_code` classes importable
    # `map_location` also moves tensors that are not part of a module
    model, load_kwargs = torch.load(model_path, map_location=device, weights_only=False)  # noqa: S614 -- written by the parent process
    if isinstance(model, ModelMeta):
        # not copied from the parent, as e.g. the dtype can depend on the device
        return cast("_Model", model.load_model(device=device, **load_kwargs))
    _move_model(model, device)
    return cast("_Model", model)


def _run_call(model: _Model, call: _Call, rows: _Rows) -> Array:
    import torch

    loaders = [
        _select_loader_rows(loader, list(range(*rows))) for loader in call.loaders
    ]
    output = getattr(model, call.method)(*loaders, **call.kwargs)
    if isinstance(output, torch.Tensor):
        # pickling a slice would include the whole tensor
        return output.detach().cpu().clone()
    return np.asarray(output)  # some cross-encoders return a list


def _send_result(
    folder: Path, results: Queue[int], result_id: int, result: _Result
) -> None:
    """Write a result to a file, and only send its id.

    If a worker is killed while it sends a large result, then the parent process would wait for the rest of it forever.
    The queue also uses shared memory for tensors, and drops results that can't be pickled.
    """
    (folder / f"result-{result_id}.pkl").write_bytes(pickle.dumps(result))
    results.put(result_id)


def _worker(
    worker_id: int,
    device: str,
    protocol: type[_Model],
    model_path: Path,
    tasks: Queue[_Task],
    results: Queue[int],
) -> None:
    """Load the model and run tasks until the process is terminated, or the parent process is gone."""
    import torch

    parent = mp.parent_process()
    if parent is None:
        raise RuntimeError("Workers must be started by another process.")
    # Processes inherit the start method, but starting dataloader processes for each chunk using spawn is slow and uses a
    # lot of memory, so this restores the default.
    mp.set_start_method(None, force=True)
    folder = model_path.parent
    try:
        model = _load_model(device, model_path)
        _validate_model(model, protocol)
        _send_result(folder, results, worker_id, _Result(model.mteb_model_meta))
    except Exception:
        error = _Result(error=traceback.format_exc())
        _send_result(folder, results, worker_id, error)
        parent.join()  # wait to be terminated, as the parent would otherwise report that this process died
        return

    call: _Call | None = None
    call_path: Path | None = None
    while True:
        try:
            task = tasks.get(timeout=_POLL_INTERVAL)
        except queue.Empty:
            call = None  # free the inputs of the last call
            if not parent.is_alive():
                os._exit(1)
            continue
        try:
            if task.call_path.with_suffix(".error").exists():
                raise RuntimeError("Skipped, as there was an error in another chunk.")
            if call is None or call_path != task.call_path:
                call = None
                call = cast(
                    "_Call",
                    torch.load(task.call_path, map_location="cpu", weights_only=False),  # noqa: S614 -- written by the parent process
                )
                call_path = task.call_path
            output = _run_call(model, call, task.rows)
            _send_result(folder, results, task.result_id, _Result(output))
        except Exception:
            # the process exits if this fails as well (e.g. no disk space), which is detected by the parent
            error = _Result(error=traceback.format_exc())
            _send_result(folder, results, task.result_id, error)


def _get_result(pool: _Pool) -> tuple[int, _Result]:
    """Wait for a result of any of the workers."""
    while True:
        # checked first, as a worker can exit after returning its last result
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
        model: ModelMeta | MTEBModels,
        devices: Sequence[str] | None = None,
        **load_kwargs: Any,
    ) -> None:
        """Configure the model. The workers are started by `start`, or by using the model as a context manager.

        Args:
            model: A model, or the metadata to load it from. Metadata is used by each worker to load the model on its
                device, and by encoders to load a model on the CPU to compute the similarity. A loaded model is copied
                to each worker and keeps its dtype. It is moved to the CPU, and remains there. It has to be picklable,
                so use the metadata if e.g. its class is defined in a function.
            devices: Device of each worker, e.g. `["cuda:0", "cuda:1"]`. Defaults to all CUDA devices.
            **load_kwargs: Arguments for `ModelMeta.load_model`, other than `device`. Can't be used with a loaded model.
        """
        if load_kwargs and not isinstance(model, ModelMeta):
            raise ValueError(
                f"{list(load_kwargs)} can't be used as the model is already loaded."
            )
        if "device" in load_kwargs:
            raise ValueError("Use `devices` instead of `device`.")

        self._source = model
        self._load_kwargs = load_kwargs
        if isinstance(model, ModelMeta) and self._protocol is CrossEncoderProtocol:
            # Only loaded and validated by the workers. It is not needed in this process, and the loaders of several
            # cross-encoders always use the GPU.
            self.mteb_model_meta = model
        else:
            if isinstance(model, ModelMeta):
                model = model.load_model(device="cpu", **load_kwargs)
            _validate_model(model, self._protocol)
            self.mteb_model_meta = model.mteb_model_meta or ModelMeta.create_empty()
            if isinstance(model, EncoderProtocol):
                self._model = model  # only used to compute the similarity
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
        model_path = Path(pool.folder.name) / "model.pt"
        # Workers are not daemons, as these can't start dataloader processes. They therefore have to be stopped before
        # multiprocessing waits for them when the interpreter exits.
        atexit.register(self.close)
        try:
            if not isinstance(self._source, ModelMeta):
                _move_model(self._source, "cpu")
            try:
                # A file rather than shared memory, which is often small (e.g. in Docker)
                torch.save((self._source, self._load_kwargs), model_path)
            except (pickle.PicklingError, AttributeError, TypeError) as e:
                raise TypeError(
                    f"{type(self._source).__name__} can't be pickled ({e}). Use a ModelMeta with a loader that is "
                    "defined at the top level of a module."
                ) from e
            for worker_id, device in enumerate(devices):
                with _select_gpu(device) as worker_device:
                    process = context.Process(
                        target=_worker,
                        args=(
                            worker_id,
                            worker_device,
                            self._protocol,
                            model_path,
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
        model_path.unlink()
        if self.mteb_model_meta is self._source and isinstance(meta, ModelMeta):
            # load_kwargs can change the metadata, which determines where the results are cached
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
        queries: Sequence[str] | None = None,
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
        # Small chunks balance the load, while large chunks allow for sorting the inputs by length
        chunk_size = min(math.ceil(n_rows / n_workers / 10), 5000)
        chunk_size = max(1, math.ceil(chunk_size / batch_size)) * batch_size
        chunks = _split_rows(n_rows, chunk_size, queries)
        if len(chunks) < min(n_workers, math.ceil(n_rows / chunk_size)):
            logger.warning(
                f"Only {len(chunks)} of {n_workers} workers are used, as all rows between the first and last "
                "occurrence of a query have to be processed by the same worker."
            )

        # Saved once, as sending the inputs with each chunk would copy in-memory datasets every time
        self._n_calls += 1
        path = Path(pool.folder.name) / f"{self._n_calls}.pt"
        call = _Call(method, loaders, {**kwargs, "show_progress_bar": False})
        try:
            torch.save(call, path, pickle_protocol=pickle.HIGHEST_PROTOCOL)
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
        """Submit the tasks and wait for all results, such that none are left for the next call.

        After the first error a file is created, such that workers skip the remaining tasks. The workers are stopped
        if this is interrupted.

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

    Pairs with the same query text, or the same id for queries without text, are scored by the same worker, as required
    by listwise rerankers. See `MultiProcessEncoder` for an example and the requirements.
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
        dataset: Any = inputs1.dataset
        if len(dataset) != len(inputs2.dataset):  # type: ignore[arg-type]
            raise ValueError("Both inputs must have the same length.")
        # `text` can also contain the instruction, and queries without text (e.g. images) are identified by their id
        column = next(
            (c for c in ("query", "text", "id") if c in dataset.features), None
        )
        return self._run(
            "predict",
            [inputs1, inputs2],
            queries=list(dataset[column]) if column else None,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )
