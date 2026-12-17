---
title: "Cache embeddings"
icon: lucide/database-zap
---

## Caching Embeddings To Re-Use Them

There are times you may want to cache the embeddings so you can re-use them. This may be true if you have multiple query sets for the same corpus (e.g. Wikipedia) or are doing some optimization over the queries (e.g. prompting, other experiments). You can setup a cache by using a simple wrapper, which will save the cache per model and task in the `<path_to_cache_dir>/<model_name>/<model_revision>/<task_name>` folder (`/` in the model name is replaced by `__`), so different models can share the same cache directory:

```python
import mteb

# define your task(s) and model above as normal
task = mteb.get_task("LccSentimentClassification")
model = mteb.get_model("sentence-transformers/static-similarity-mrl-multilingual-v1")

# wrap the model with the cache wrapper
from mteb.models.cache_wrappers import CachedEmbeddingWrapper

model_with_cached_emb = CachedEmbeddingWrapper(model, cache_path="path_to_cache_dir")
# run as normal
results = mteb.evaluate(model_with_cached_emb, tasks=[task])
```

For tasks that use query and document prompts, embeddings are stored separately in `<path_to_cache_dir>/<model_name>/<model_revision>/<task_name>/<prompt_type>` so that inputs encoded with different prompts cannot share cached vectors.

If you want to directly access the cached embeddings (e.g. for subsequent analyses) follow this example:

```python
import numpy as np
from mteb.models.cache_wrappers.cache_backends import NumpyCache

# Access the memory-mapped file and convert to array
vector_map = NumpyCache(
    "path_to_cache_dir/sentence-transformers__static-similarity-mrl-multilingual-v1/<model_revision>/LccSentimentClassification"
)
vector_map.load()
vectors = np.asarray(vector_map.vectors)

# Remove all "placeholders" in the embedding cache
zero_mask = (vectors == 0).all(axis=1)
vectors = vectors[~zero_mask]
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
