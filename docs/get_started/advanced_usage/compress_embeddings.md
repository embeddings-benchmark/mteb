---
title: "Compress embeddings"
icon: lucide/minimize-2
---

## Compressing Embeddings

Storing dense embeddings for later re-use, i.e. as an index to enable retrieval, requires significant amounts of storage, especially for large corpora. An easy way to alleviate this issue is to compress the embeddings by representing each embedding dimension with a lower number of bits, i.e. going from 32 bits to 8, which will consume four times less storage. While reducing storage consumption, however, embedding compression can lead to reduced performance. You can evaluate the performance of compressed embeddings for a model by using the [`CompressionWrapper`][mteb.models.compression_wrappers.compression_wrapper.CompressionWrapper] class:

```python
import mteb
from mteb.models import CompressionWrapper
from mteb.types import OutputDType

# define your task(s) and model above as normal
task = mteb.get_task("AILACasedocs")
model = mteb.get_model("intfloat/multilingual-e5-large-instruct")

# wrap the model with the compression wrapper
model_with_compression = CompressionWrapper(model, output_dtype=OutputDType.INT8)
# run as normal
results = mteb.evaluate(model_with_compression, tasks=[task])
```

The `output_dtype` parameter determines the precision to which embeddings are compressed. Consult the [`OutputDType`][mteb.types.OutputDType] class for the available dtypes; note that it also names dtypes used elsewhere for model loading, and passing one that is not a compression level (such as `FLOAT32`) raises a `ValueError` once you call `encode()` (the wrapper does not validate `output_dtype` at construction time).

### Binary embeddings

`OutputDType.BINARY` keeps only the sign of each dimension, as 1 or -1. Cosine and dot product between such vectors rank documents like the Hamming distance that binary indexes use.

### Threshold Estimation

#### How it works

When compressing to integer output types, i.e. int8, floating point numbers are mapped to discrete integer values. This requires estimating thresholds to determine which range of floats is mapped to a specific integer. For this, the wrapper calculates the minimum and maximum values per embedding dimension, then rounds each value to the nearest of 2^x evenly spaced levels in between, with x being the number of bits to compress to, i.e. 8. The thresholds are estimated separately for each `encode()` call, so the integers are mapped back to the original scale before computing similarities.

#### Clipping embeddings

Naturally, the process described above is prone to outliers, i.e. maximum and minimum values that rarely occur and are far outside the usual value range. As a result, the integer distribution of the compressed embeddings can be highly imbalanced. To ensure a better value distribution, the top and bottom x percentile of embedding values can be clipped:

```python
import mteb
from mteb.models import CompressionWrapper
from mteb.types import OutputDType

model = mteb.get_model("intfloat/multilingual-e5-large-instruct")
model_with_compression = CompressionWrapper(
    model, output_dtype=OutputDType.INT8, clipping_margin=(0.025, 0.975)
)
```

## Pooling multivector tokens
`MultiVectorWrapper` supports hierarchical token pooling with `sentence-transformers >= 6.1.0`. Set `token_pooling` to `"HierarchicalTokenPooling"` and pass constructor arguments through `token_pooling_args`. Pooling merges similar document token vectors, reducing the number of vectors stored and scored during retrieval. Queries remain unpooled by default.

```python
import mteb

model = mteb.get_model(
    "perplexity-ai/pplx-embed-v2-late-0.6b",
    token_pooling="HierarchicalTokenPooling",
    token_pooling_args={"pool_factor": 2},
)
```

For all available parameters, see the Sentence Transformers [`HierarchicalTokenPooling` API reference](https://www.sbert.net/docs/package_reference/multi_vector_encoder/modules.html#sentence_transformers.multi_vector_encoder.modules.HierarchicalTokenPooling). For configuration guidance, see [Choosing a Pooling Budget](https://www.sbert.net/examples/multi_vector_encoder/training/token_pooling/README.html#choosing-a-pooling-budget).

??? example "Effect of token pooling on retrieval performance"
    We evaluated [`ai-forever/FRIDA-Embeddings-V2-2B`](https://huggingface.co/ai-forever/FRIDA-Embeddings-V2-2B) on the 10 Vidore3 retrieval tasks, sweeping `max_tokens` in `token_pooling_args` and comparing against the unpooled multi-vector model and a single-vector variant. Scores are the mean nDCG@10 across tasks, averaged over subsets.

    | Setting | Mean nDCG@10 | Relative to unpooled |
    |---|---|---|
    | Unpooled (MaxSim) | 0.616 | - |
    | `max_tokens=512` | 0.616 | +0.0% |
    | `max_tokens=256` | 0.615 | -0.1% |
    | `max_tokens=128` | 0.613 | -0.6% |
    | `max_tokens=64` | 0.606 | -1.7% |
    | `max_tokens=32` | 0.588 | -4.6% |

    ![Effect of token pooling on Vidore3 retrieval](../../images/visualizations/token_pooling_results.png)

    Pooling down to 256 or 512 tokens leaves retrieval quality essentially unchanged, while more aggressive pooling trades a small amount of quality for fewer stored vectors. The best budget depends on your corpus and storage constraints.
