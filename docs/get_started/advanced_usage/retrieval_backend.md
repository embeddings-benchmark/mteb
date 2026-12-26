---
title: "Retrieval backend"
icon: lucide/scan-search
---


# Retrieval Search backend

!!! note "Available since 2.3.0"
    This feature was introduced in version **2.3.0**.

For some large dataset search can take a lot of time and memory. To reduce this you can use [`FaissSearchIndex`][mteb.models.search_encoder_index.search_indexes.faiss_search_index.FaissSearchIndex]. To work with it install:

```bash
# pip
pip install mteb[faiss-cpu]

# or uv
uv add "mteb[faiss-cpu]"
```

Usage example:
```python
import mteb
from mteb.models import SearchEncoderWrapper
from mteb.models.search_encoder_index import FaissSearchIndex

model = mteb.get_model(...)
index_backend = FaissSearchIndex(model)
model = SearchEncoderWrapper(model, index_backend=index_backend)
...
```

For example running `minishlab/potion-base-2M` on `SWEbenchVerifiedRR` took 694 seconds instead of 769.

## Multi-vector search with MUVERA

[`MuveraSearchIndex`][mteb.models.search_encoder_index.search_indexes.muvera_search_index.MuveraSearchIndex] uses
[MUVERA](https://arxiv.org/abs/2405.19504) to shortlist documents by inner product, then applies the model's
MaxSim scorer to their original token vectors. This trades memory for fewer MaxSim comparisons. Documents
outside the shortlist can be missed, so report the index settings alongside retrieval scores.

Install `fastembed>=0.10.0` for the encoder in this example. Given a `MultiVectorWrapper` named `model` and
its precomputed `documents` and `queries` (one token matrix per input):

```python
from fastembed.postprocess.muvera import Muvera
from mteb.models.search_encoder_index import MuveraSearchIndex

document_ids = [str(i) for i in range(len(documents))]
encoder = Muvera(
    dim=documents[0].shape[1], k_sim=4, dim_proj=16, r_reps=8, random_seed=42
)
index = MuveraSearchIndex(encoder, num_candidates=100)
index.add_documents(documents, document_ids)
scores, positions = index.search(queries, top_k=10, similarity_fn=model.similarity)
```

For models with closely clustered token vectors such as AnswerAI ColBERT Small, pass
`center=Muvera.compute_center(documents)` to `Muvera` with NumPy document matrices. This subtracts
the corpus mean from both query and document tokens for shortlisting only. Check recall on your corpus.

Increasing `num_candidates` to the corpus size recovers exhaustive search. With `top_ranked`, each
shortlist is restricted to the supplied IDs and positions refer to that query's candidate list.
