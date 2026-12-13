---
title: "Speeding up Evaluations"
icon: lucide/zap
---

# Speeding up Evaluations

Evaluation in MTEB consists of three main components: 1) downloading the dataset, 2) encoding of the samples, and 3) the evaluation. Typically, the most notable bottlenecks are either in the encoding step or in the download step. Where this bottleneck is depends on the tasks that you evaluate on and the models that you evaluate.

If you find that any of our design decisions prevents you from running the evaluation efficiently, do feel free to create an [issue](https://github.com/embeddings-benchmark/mteb/issues).

!!! info
    In version `2.1.4` an [issue](https://github.com/embeddings-benchmark/mteb/pull/3518) was found that caused the GPU and CPU to idle during evaluation of retrieval/reranking tasks. We suggest upgrading to `mteb>=2.2.0`.

## Speeding up the Model

MTEB is an evaluation framework, and therefore, we try to avoid doing inference optimizations. However, here are a few tricks to speed up inference.

First of all, it is possible to pass directly to the model loader:
```python
import mteb

meta = mteb.get_model_meta("intfloat/multilingual-e5-small")

kwargs = dict(
    device="cuda",  # use a gpu
    model_kwargs={"torch_dtype": "float16"},  # use low-precision
)

model = meta.load_model(**kwargs)  # passed to model loader, e.g. SentenceTransformer
```

This e.g., allows you to use all the [inference optimization tricks](https://sbert.net/docs/sentence_transformer/usage/efficiency.html) from sentence-transformers. However, in general, you can always pass `device`.

If you can't find the required keyword argument, a solution might be to extract the model:
```python
model = meta.load_model(**kwargs)
# extract model
sentence_trf_model = model.model

# optimizations:
sentence_trf_model.half()  # half precision
```

A last option is to make a [custom implementation](defining_the_model.md#using-a-custom-model) of the model. This way you have full flexibility of how the model handles the input.

## Multi-GPU evaluation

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

From the [command line](cli.md), pass several devices. This uses the wrapper that matches the type of the model:

```bash
mteb evaluate -m intfloat/multilingual-e5-small -t NanoArguAnaRetrieval --device cuda:0 cuda:1
```

!!! warning "Guard the main module"
    The workers are started using `spawn`, which imports the main script again. Scripts therefore **must** start the workers within an `if __name__ == "__main__":` block.

### Loading the model

Pass the metadata of the model, rather than a loaded model. Each worker loads the model directly on its own device. `MultiProcessEncoder` also loads a copy on the CPU in the main process, which computes the similarity. `MultiProcessCrossEncoder` does not load the model in the main process.

Arguments for the loader of the model are passed as keyword arguments, as for `ModelMeta.load_model`. For example, to load a Sentence Transformers model in half precision:

```python
import mteb
from mteb.models import MultiProcessEncoder

if __name__ == "__main__":
    meta = mteb.get_model_meta("intfloat/multilingual-e5-small")
    tasks = mteb.get_tasks(tasks=["NanoArguAnaRetrieval"])

    with MultiProcessEncoder(
        meta, devices=["cuda:0", "cuda:1"], model_kwargs={"torch_dtype": "float16"}
    ) as model:
        results = mteb.evaluate(model, tasks)
```

Which arguments are accepted depends on the loader of the model. As with `mteb.get_model`, they are recorded in the `experiment_kwargs` of the metadata, so the results are saved as a separate experiment. They therefore have to be JSON-serializable, e.g. `"float16"` rather than `torch.float16`.

### Custom models

This also works for [custom models](defining_the_model.md#using-a-custom-model), if they have a `ModelMeta` with a `loader`. The loader has to be defined at the top level of an importable module, i.e. not within a function or a notebook, as it is sent to the workers.

If the output for an input depends on other inputs or on previous calls, e.g. for contextual embeddings, then splitting the inputs changes the results. Set `supports_multi_process = False` on the class of such a model to raise an error instead. This can't be detected automatically.

The same applies to listwise rerankers, which score the documents of a query jointly, as the pairs are split over the workers without regard to their query. The listwise rerankers in mteb raise an error.

??? note "Caching and compression"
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
- **Memory and disk space:** each worker has a copy of the model, as does the main process for encoders. Each worker also has its own copy of datasets that are held in memory. The inputs and outputs of each call are also written to temporary files, so make sure that the temporary directory has enough space (it can be changed using `TMPDIR`).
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

## Reduce Memory During Evaluation

For retrieval tasks, the corpus is encoded in chunks of 50,000 documents. If you run out of memory on large corpora, you can lower the chunk size by wrapping the model in a `SearchEncoderWrapper`:

```python
import mteb
from mteb.models import SearchEncoderWrapper

model = mteb.get_model(...)
model = SearchEncoderWrapper(model, corpus_chunk_size=512)
mteb.evaluate(model, task)
```


## Speeding up Data Loading

By default, datasets are loaded and transformed in a single process. On larger machines, you can use more processes by setting `num_proc`:

=== "Python"
    ```python
    results = mteb.evaluate(model, tasks, num_proc=8)
    ```
=== "CLI"
    ```bash
    mteb evaluate -t NanoArguAnaRetrieval       -m sentence-transformers/static-similarity-mrl-multilingual-v1       --num-proc 8
    ```

## Speeding Download

The simplest way to speed up downloads is by using Huggingface's [`xet`](https://huggingface.co/blog/xet-on-the-hub). You can use this simply using:

```bash
# pip
pip install mteb[xet]

# or uv
uv add "mteb[xet]"
```

For one of the larger datasets, `MrTidyRetrieval` (~15 GB), we have seen speed-ups from ~40 minutes to ~30 minutes while using `xet`.
