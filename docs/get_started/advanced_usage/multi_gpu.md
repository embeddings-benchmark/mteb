---
title: "Multi-GPU evaluation"
icon: lucide/cpu
---

## Evaluating on Multiple GPUs

[`MultiProcessEncoder`][mteb.models.MultiProcessEncoder] runs a copy of the model on each GPU, and distributes the inputs of each task over them:

```python
import mteb
from mteb.models import MultiProcessEncoder

if __name__ == "__main__":
    meta = mteb.get_model_meta("intfloat/multilingual-e5-small")
    tasks = mteb.get_tasks(tasks=["NanoArguAnaRetrieval"])

    with MultiProcessEncoder(meta, devices=["cuda:0", "cuda:1"]) as model:
        results = mteb.evaluate(model, tasks, encode_kwargs={"batch_size": 32})
```

Use [`MultiProcessCrossEncoder`][mteb.models.MultiProcessCrossEncoder] in the same way for cross-encoders. By default, all available CUDA devices are used. The workers are reused for all tasks, and are stopped at the end of the `with` block. Alternatively, call `start()` and `close()`.

!!! warning "Guard the main module"
    The workers are started using `spawn`, which imports the main script again. Scripts therefore **must** start the workers within an `if __name__ == "__main__":` block.

### Metadata or a loaded model

You can pass either the metadata, along with any arguments for the model loader (e.g. `MultiProcessEncoder(meta, embed_dim=256)`), or a loaded model. Changes to a loaded model are kept:

```python
import mteb
from mteb.models import MultiProcessEncoder

if __name__ == "__main__":
    model = mteb.get_model("intfloat/multilingual-e5-small")
    model.model.half()
    tasks = mteb.get_tasks(tasks=["NanoArguAnaRetrieval"])

    with MultiProcessEncoder(model, devices=["cuda:0", "cuda:1"]) as multi_process_model:
        results = mteb.evaluate(multi_process_model, tasks)
```

If you pass the metadata, each worker loads the model directly on its own device. `MultiProcessEncoder` also loads a copy on the CPU in the main process, which computes the similarity. `MultiProcessCrossEncoder` does not load the model in the main process.

A loaded model is copied to each worker and keeps its dtype, which can depend on the device it was loaded on. As in Sentence Transformers, the model itself is moved to the CPU, and remains there afterwards. Pass the metadata instead for models that:

- can't be pickled, e.g. as their class is defined within a function. This raises an error.
- choose their dtype based on the device, unless you loaded the model on a GPU.
- use `DataParallel`. Each worker can then only use its own GPU, so the model has to fit on a single GPU.

### Custom models

This also works for [custom models](../usage/defining_the_model.md#using-a-custom-model). Their class, or the `loader` of their `ModelMeta`, has to be defined at the top level of an importable module, i.e. not within a function or a notebook.

If the output for an input depends on other inputs or on previous calls, e.g. for contextual embeddings, then splitting the inputs changes the results. Set `supports_multi_process = False` on the class of such a model to raise an error instead. This can't be detected automatically.

All pairs with the same query text are sent to the same worker, so listwise rerankers that group candidates by query are supported. Queries without text, such as images, are grouped by their id instead. To keep the results of these rerankers the same, all pairs between the first and last occurrence of a query are sent to the same worker. If the same query text occurs several times, e.g. for image queries with the same instruction, some GPUs might therefore not be used, which logs a warning.

### Caching and compression

Wrap the multi-process model with the other wrapper, rather than the other way around:

```python
import mteb
from mteb.models import CachedEmbeddingWrapper, MultiProcessEncoder

if __name__ == "__main__":
    meta = mteb.get_model_meta("intfloat/multilingual-e5-small")
    tasks = mteb.get_tasks(tasks=["NanoArguAnaRetrieval"])

    with MultiProcessEncoder(meta, devices=["cuda:0", "cuda:1"]) as model:
        cached_model = CachedEmbeddingWrapper(model, "path_to_cache_dir")
        results = mteb.evaluate(cached_model, tasks)
```

The `int8` and `uint8` values of `precision` are rejected, as they are calibrated on the embeddings of all inputs. Use a [`CompressionWrapper`][mteb.models.CompressionWrapper] around the `MultiProcessEncoder` instead. Models that calibrate their outputs internally should not be used with these wrappers.

### Resource usage

- **Batch size:** `batch_size` applies to each worker, so it does not need to be changed based on the number of GPUs.
- **Memory and disk space:** each worker has a copy of the model, as does the main process for encoders and loaded models. Each worker also has its own copy of datasets that are held in memory. The model, and the inputs and outputs of each call, are also written to temporary files, so make sure that the temporary directory has enough space (it can be changed using `TMPDIR`).
- **Shared memory:** the workers do not use shared memory, but dataloader processes do if `num_proc` is larger than one. In Docker, you might then have to increase its size, e.g. using `--shm-size` or `--ipc=host`.
- **Data loading:** `num_proc` applies to each worker, so you might have to reduce it based on the number of GPUs.
- **Starting the workers:** it takes time to start the workers and load the models, so small tasks might not become faster.

### Limitations

- Scores can differ slightly from those of a single process, as inputs can be batched differently.
- Only inference is distributed. The similarity is computed in the main process.
- Late-interaction models and models that implement their own search are not supported.
- Encoders that ignore `device="cpu"`, e.g. as they use `device_map="auto"`, are not supported.
- A model has to fit on a single GPU, as it is not split over multiple GPUs.
- Models that are accessed using an API do not use the GPU, so they do not benefit from this.
- Each CUDA worker can only access its own GPU. Other accelerators, such as `xpu:0` or `npu:0`, are passed to the loader as is, and have not been tested.
