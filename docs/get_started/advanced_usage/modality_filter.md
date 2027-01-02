---
title: "Filter input modalities"
icon: lucide/list-filter
---

## Filtering Input Modalities

Multimodal document-retrieval corpora can provide both page images and extracted text. To compare one input modality at a time—for example, a text-only baseline on a ViDoRe-style task—wrap a multimodal model with [`EncoderModalityFilterWrapper`][mteb.models.EncoderModalityFilterWrapper]. This example evaluates only the OCR text in the IRPapers corpus, whose documents also contain page images:

```python
import mteb
from mteb.models import EncoderModalityFilterWrapper

task = mteb.get_task("IRPapersT2ITRetrieval")
model = mteb.get_model("vidore/colpali-v1.3")

text_corpus_model = EncoderModalityFilterWrapper(model, corpus_modalities=["text"])
results = mteb.evaluate(text_corpus_model, tasks=[task])
```

The table reports recall@5 on the `IRPapersT2ITRetrieval` train split (180 queries and 3,230 page documents). The unwrapped model receives both corpus inputs.

| Model | Text + image | Text only | Image only |
|---|---:|---:|---:|
| `openai/clip-vit-base-patch32` | 0.0222 | 0.0722 | 0.0278 |
| `google/siglip-base-patch16-224` | 0.1056 | 0.1333 | 0.0667 |
| `google/siglip2-base-patch16-224` | 0.0167 | 0.0222 | 0.0333 |

For these three small CLIP-style models, the text-only corpus scored higher than the combined input.

Use `CrossEncoderModalityFilterWrapper` for cross-encoders and `SearchModalityFilterWrapper` for search models. Each wrapper filters input at the corresponding encode, predict, index, or search boundary. Use `query_modalities` to filter retrieval queries, or `modalities` as the shared fallback for both sides. If the model declares its `ModelMeta.modalities`, every selected modality must be one of them, and at least one selected modality must match an input column of the task data. Side-specific selections follow the prompt type of each encode call and work only when queries and documents are encoded separately; otherwise use `modalities`. The selected values are recorded in the model's experiment metadata.
