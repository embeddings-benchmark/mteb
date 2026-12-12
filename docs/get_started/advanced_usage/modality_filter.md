---
title: "Filter input modalities"
icon: lucide/list-filter
---

## Filtering Input Modalities

Multimodal document-retrieval corpora can provide both page images and extracted text. To compare one input modality at a time—for example, a text-only baseline on a ViDoRe-style task—wrap a multimodal model with [`ModalityFilterWrapper`][mteb.models.modality_filter_wrappers.modality_filter_wrapper.ModalityFilterWrapper]. This example evaluates only the OCR text in the IRPapers corpus, whose documents also contain page images:

```python
import mteb
from mteb.models import ModalityFilterWrapper

task = mteb.get_task("IRPapersT2ITRetrieval")
model = mteb.get_model("vidore/colpali-v1.3")

text_corpus_model = ModalityFilterWrapper(model, corpus_modalities=["text"])
results = mteb.evaluate(text_corpus_model, tasks=[task])
```

Use `query_modalities` to filter retrieval queries, or `modalities` as the shared fallback for both sides. If the model declares its `ModelMeta.modalities`, every selected modality must be one of them, and at least one selected modality must match an input column of the task data. Side-specific selections follow the prompt type of each encode call and work only when queries and documents are encoded separately; otherwise use `modalities`. The selected values are recorded in the model's experiment metadata.
