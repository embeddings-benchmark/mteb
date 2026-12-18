---
title: "Cache embeddings"
icon: lucide/database-zap
---

## Caching Embeddings To Re-Use Them

Caching embeddings lets you reuse the same corpus across multiple query sets or prompt experiments.
`CachedEmbeddingWrapper` stores embeddings in `<cache_path>/<model_name>/<model_revision>/<task_name>`,
replacing `/` in the model name with `__`.

Use a separate `cache_path` for each unnamed model. Models without a name store embeddings directly
under `<cache_path>/<task_name>`, so sharing a directory can silently return another model's vectors.
The same risk applies when two models share a placeholder name and revision.

```python
import mteb
from mteb.models.cache_wrappers import CachedEmbeddingWrapper

task = mteb.get_task("LccSentimentClassification")
model = mteb.get_model("sentence-transformers/static-similarity-mrl-multilingual-v1")
cached_model = CachedEmbeddingWrapper(model, cache_path="embedding_cache")
results = mteb.evaluate(cached_model, tasks=[task])
```

Tasks that use query and document prompts store each prompt type in a separate subdirectory of the task folder. Runs with non-default model keyword arguments, or `encode_kwargs` other than `batch_size` and `show_progress_bar` (such as `precision` or `truncate_dim`), are stored in an `experiments/` subdirectory. Embeddings encoded with a task prompt (the task metadata's `prompt` for the encoded role) are stored in a `task_prompts/<prompt_hash>/` subdirectory, so changing a task's prompt doesn't reuse embeddings made with the old one.

Each cache directory records the mteb version that created it in an `mteb_version` file. The cache key doesn't cover mteb's own code, such as a model's default prompts, so mteb warns when it reuses embeddings cached by another version. Delete the directory to compute them again.

To read the embeddings from the example above, build the cache path from the model and task metadata.

```python
import numpy as np
from mteb.models.cache_wrappers.cache_backends import NumpyCache

meta = model.mteb_model_meta
model_dir = cached_model.cache_path / meta.model_name_as_path() / meta.revision
vector_map = NumpyCache(model_dir / task.metadata.name)
vector_map.load()

# Read only the populated rows of the memory-mapped array.
n_vectors = len(vector_map.hash_to_index)
vectors = np.asarray(vector_map.vectors[:n_vectors])
```

### Different Cache backends

By default, the [`CachedEmbeddingWrapper`][mteb.models.CachedEmbeddingWrapper] uses a NumPy memmap backend ([`NumpyCache`][mteb.models.cache_wrappers.cache_backends.NumpyCache]) to store embeddings. However, you can also use other backends, such as [`FAISS`][mteb.models.cache_wrappers.cache_backends.FaissCache], or provide your own custom backend that implements the [`CacheBackendProtocol`][mteb.models.cache_wrappers.CacheBackendProtocol] by passing it as the `cache_backend` parameter when initializing the [`CachedEmbeddingWrapper`][mteb.models.CachedEmbeddingWrapper]. For example:

```python
import mteb
from mteb.models.cache_wrappers.cache_backends import FaissCache
from mteb.models import CachedEmbeddingWrapper

model = mteb.get_model(...)
cachedmodel = CachedEmbeddingWrapper(model, "cache_dir", cache_backend=FaissCache)
```

### Sparse and multi-vector models

Sparse encoders (e.g. SPLADE) are cached with [`SparseCache`][mteb.models.cache_wrappers.cache_backends.SparseCache], which stores only the non-zero entries of each embedding and returns them in the same form (sparse or dense) the model produced:

```python
import mteb
from mteb.models import CachedEmbeddingWrapper
from mteb.models.cache_wrappers.cache_backends import SparseCache

model = mteb.get_model(
    "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill"
)
cached_model = CachedEmbeddingWrapper(model, "cache_dir", cache_backend=SparseCache)
```

Multi-vector (late-interaction) models only support search tasks and don't expose an `encode` method, so they are wrapped with [`CachedMultiVectorWrapper`][mteb.models.CachedMultiVectorWrapper] instead. It stores the per-token embeddings of each input with [`MultiVectorCache`][mteb.models.cache_wrappers.cache_backends.MultiVectorCache]:

```python
import mteb
from mteb.models import CachedMultiVectorWrapper

model = mteb.get_model("lightonai/LateOn")
cached_model = CachedMultiVectorWrapper(model, "cache_dir")
results = mteb.evaluate(cached_model, tasks=[mteb.get_task("NanoArguAnaRetrieval")])
```
