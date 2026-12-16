---
title: "Adding a Model"
icon: lucide/bot
---


## Adding a model to the Leaderboard

The MTEB Leaderboard is available [here](https://leaderboard.mteb.org/). To submit to it:

1. Add the [model meta](#adding-a-model-implementation) to `mteb`
2. [Evaluate](../get_started/usage/get_started.md#evaluating-a-model) the desired model using `mteb` on the [benchmarks](../get_started/usage/selecting_tasks.md#selecting-a-benchmark)
3. Push the results to the [results repository](https://github.com/embeddings-benchmark/results) via a PR. Once merged they will appear on the leaderboard after a day.

!!! tip "Requesting an evaluation"

    If you want a model to be evaluated but are not submitting the results yourself, open an [Evaluation Request](https://github.com/embeddings-benchmark/mteb/issues/new?template=eval_request.yaml) issue instead and fill out the required information.

    Maintainers prioritize evaluation requests for private subsets or cases where community contributors cannot run the benchmark directly. We aim to run a private evaluation within 7 working days of the request. For public benchmarks, the fastest path is still to run the evaluation locally and submit the results PR.

!!! info Submitting Evaluation Results

    This section contains info on how to submit a model implementation. If you wish to submit a model results see [submit results](./submitting_results.md).

## Adding a model implementation

Adding a model implementation to `mteb` is quite straightforward.
Typically, it only requires that you fill in metadata about the model and add it to the [model directory](https://github.com/embeddings-benchmark/mteb/blob/main/mteb/models/model_implementations):

??? example "Adding a ModelMeta object"
    ```python
    from mteb.models import ModelMeta, SentenceTransformerEncoderWrapper
    from mteb.types import OutputDType

    my_model = ModelMeta(
        name="model_name",
        loader=SentenceTransformerEncoderWrapper,
        languages=["eng-Latn"],  # follows ISO 639-3 and BCP-47
        open_weights=True,
        revision="5617a9f61b028005a4858fdac845db406aefb181",
        release_date="2025-01-01",
        n_parameters=568_000_000,
        memory_usage_mb=2167,
        embed_dim=4096,
        license="mit",
        max_tokens=8194,
        reference="https://huggingface.co/user-or-org/model-name",
        similarity_fn_name="cosine",
        framework=["Sentence Transformers", "PyTorch"],
        use_instructions=False,
        public_training_code="https://github.com/user-or-org/my-training-code",
        public_training_data="https://huggingface.co/datasets/user-or-org/full-dataset",
        training_datasets={"MSMARCO"},  # if you trained on the MSMARCO training set
        output_dtypes=[
            OutputDType.FLOAT32,
            OutputDType.INT8,
            OutputDType.BINARY,
        ],
    )
    ```

This works for all [Sentence Transformers](https://sbert.net) compatible models. Once filled out, you can submit your model to `mteb` by submitting a PR.

You can generate it automatically by using:

=== "General model from hub"
    ```python
    from mteb.models import ModelMeta

    meta = ModelMeta.from_hub("Qwen/Qwen3-Embedding-0.6B")
    print(meta.to_python())
    ```

=== "For Sentence transformers model"
    ```python
    from mteb.models import ModelMeta
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device="cpu")
    meta = ModelMeta.from_sentence_transformer_model(model)
    print(meta.to_python())
    ```

=== "For CrossEncoder"
    ```python
    from mteb.models import ModelMeta
    from sentence_transformers import CrossEncoder

    model = CrossEncoder("Qwen/Qwen3-Reranker-0.6B", device="cpu")
    meta = ModelMeta.from_cross_encoder(model)
    print(meta.to_python())
    ```


The generated metadata is a draft, see [`ModelMeta.from_hub`][mteb.models.model_meta.ModelMeta.from_hub] for what to check.

### Matryoshka embeddings

If the model supports Matryoshka embeddings, specify `embed_dim` as a list of dimensions:

```python
my_model = ModelMeta(
    name="custom/my_model",
    embed_dim=[128, 256, 512, 1024],
    ...,
)
```

### Calculating the Memory Usage

To calculate `memory_usage_mb`, run:

```py
model_meta = mteb.get_model_meta("model_name")
model_meta.calculate_memory_usage_mb()
```

### Adding instruction models

Some models, such as the [E5 models](https://huggingface.co/papers/2402.05672), use instructions or prefixes.
You can directly add the prompts when saving and uploading your model to the Hub. Refer to this [configuration file as an example](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5/blob/3b5a16eaf17e47bd997da998988dce5877a57092/config_sentence_transformers.json).

However, you can also add these directly to the model configuration:

```python
model = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs=dict(
        model_prompts={
           "query": "query: ",
           "passage": "passage: ",
        },
    ),
    ...
)
```

For instruction models that use `InstructSentenceTransformerModel` (or another wrapper built on `AbsEncoder.get_instruction`), instructions defined in `prompts_dict` are selected in the following order by default:

1. Task name prompt from `prompts_dict` (`PromptSource.CUSTOM_PROMPT`)
2. Task type prompt from `prompts_dict` (`PromptSource.TASK_TYPE_PROMPT`)
3. Prompt type (`"query"` or `"document"`) prompt from `prompts_dict` (`PromptSource.ENCODE_TYPE_PROMPT`)
4. Prompt defined in the task metadata (`PromptSource.DEFAULT_TASK_PROMPT`)

This means that generic task type or prompt type prompts override the prompt defined in the task.
If you want the prompt from the task metadata to take priority over the generic prompts of the model, change the order with `prompt_priority`:

```python
from mteb.models.abs_encoder import PromptSource

model = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template="Instruct: {instruction}\nQuery: ",
        prompts_dict={"query": "Given a query, retrieve relevant passages"},
        prompt_priority=[
            PromptSource.CUSTOM_PROMPT,
            PromptSource.DEFAULT_TASK_PROMPT,
            PromptSource.TASK_TYPE_PROMPT,
            PromptSource.ENCODE_TYPE_PROMPT,
        ],
    ),
    ...
)
```

### Using a custom Implementation

Before writing your own, check whether an existing wrapper can run the model:

- `SentenceTransformerEncoderWrapper` for Sentence Transformers models, or `InstructSentenceTransformerModel` for [instruction models](#adding-instruction-models).
- `SparseEncoderWrapper` for Sentence Transformers `SparseEncoder` models.
- `MultiVectorWrapper` for Sentence Transformers `MultiVectorEncoder` models.

These are the most common ones. Many more are in the [model implementations](https://github.com/embeddings-benchmark/mteb/blob/main/mteb/models/model_implementations), so check how similar models are implemented there.

Write a custom implementation only if none of these can run the model the way its authors do.

If you need to use a custom implementation, you can specify the `loader` parameter in the [`ModelMeta`][mteb.models.model_meta.ModelMeta] class. It should implement one of the following protocols: [Encoder][mteb.models.EncoderProtocol], [CrossEncoder][mteb.models.CrossEncoderProtocol], or [Search][mteb.models.SearchProtocol].

??? example "Custom Model Implementation"
    ```python
    from mteb.models.abs_encoder import AbsEncoder
    from mteb.types import PromptType, Array
    import numpy as np


    class CustomModel(AbsEncoder):
        def __init__(self, model_name: str, revision: str, **kwargs):
            pass  # your initialization of model here

        def encode(
            self,
            inputs: DataLoader[BatchedInput],
            *,
            task_metadata: TaskMetadata,
            hf_split: str,
            hf_subset: str,
            prompt_type: PromptType | None = None,
            **kwargs,
        ) -> Array:

            arrays = []
            for batch in inputs:
                documents = batch["text"]
                # embed documents:
                embed_dim = 100
                arrays.append(np.zeros((len(documents), embed_dim)))

            embeddings = np.concatenate(arrays)
            return embeddings
    ```

Then you can specify the `loader` parameter in the `ModelMeta` class:

```python
your_model = ModelMeta(
    loader=CustomModel,
    loader_kwargs={...},
    ...
)
```


### Loading dependencies only when needed

`mteb` imports every model implementation to list models and read their metadata, for example in `mteb.get_model_metas()`, the leaderboard, or when loading results. To keep this fast, a model file should only load the packages it depends on (`torch`, `transformers`, `sentence_transformers` or any model-specific
package) when the model is actually used, not when the file is imported.

This means nothing that runs at import time may use them: top-level imports, decorators, default arguments, base classes and values inside `ModelMeta(...)`. The patterns below cover the common cases.

=== "Imports"
    Import packages inside the functions that use them. Imports needed only for type hints go under `TYPE_CHECKING`:

    ```python
    from __future__ import annotations

    from typing import TYPE_CHECKING

    if TYPE_CHECKING:
        import torch  # only used in type hints


    class MyModel(AbsEncoder):
        def __init__(self, model_name: str, revision: str, **kwargs):
            from transformers import AutoModel  # not at the top of the file

            self.model = AutoModel.from_pretrained(model_name, revision=revision)

        def encode(self, inputs, **kwargs) -> torch.Tensor: ...
    ```

    For optional packages, also add them as a requirement group, see [Adding model dependencies](#adding-model-dependencies).

=== "No-grad / inference mode"
    Use `torch.no_grad()` or `torch.inference_mode()` as a context manager instead of a decorator,
    since a decorator runs when the file is imported:

    ```python
    def encode(self, inputs, **kwargs):
        import torch

        with torch.inference_mode():  # instead of @torch.inference_mode()
            ...
    ```

=== "Device"
    Default `device` to `None` and pick one inside the function, since a default argument runs when the file is imported. A device passed by the user is always used as is:

    ```python
    def __init__(self, model_name: str, revision: str, device: str | None = None, **kwargs):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
    ```

    To default to MPS on Apple Silicon, check for it explicitly:

    ```python
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    ```

=== "Dtypes"
    `ModelMeta` entries are created when the file is imported, so name dtypes with [`OutputDType`][mteb.types.OutputDType] instead of passing a `torch.dtype`:

    ```python
    model = ModelMeta(
        loader=MyWrapper,
        loader_kwargs=dict(torch_dtype=OutputDType.BF16),  # not torch.bfloat16
        ...
    )
    ```

    `OutputDType` is a string enum, so `transformers` accepts it directly, and `OutputDType.get_dtype()` returns the matching `torch.dtype`.

=== "torch.nn.Module subclasses"
    A class that subclasses `torch.nn.Module` needs torch when it is defined, so define it inside the
    function that uses it:

    ```python
    class MyModel(AbsEncoder):
        def __init__(self, model_name: str, revision: str, **kwargs):
            import torch

            class Pooler(torch.nn.Module):
                def forward(self, hidden_states):
                    return hidden_states.mean(dim=1)

            self.pooler = Pooler()
    ```

### Adding model dependencies
If you are adding a model that requires additional dependencies, you can add them to the `pyproject.toml` file, under optional dependencies:

```toml
voyageai = ["voyageai>=1.0.0,<2.0.0"]
```

This ensures that the implementation does not break if a package is updated.

As it is an optional dependency, you can't use top-level dependencies, but will instead have to use import inside the wrapper scope:

??? example "Adding optional dependencies"
    ```python

    class VoyageAIModel:
        def __init__(self, model_name: str, revision: str, **kwargs) -> None:
            import voyageai
            ...

    # in the model meta specify the requirement group:
    voyage_model = ModelMeta(
        name="...",
        extra_requirements_groups=["voyageai"],
        ...
    )
    ```

If the model needs a specific version of a package that mteb already installs, such as `transformers`, `sentence-transformers` or `torch`, add the version to `extra_requirements_groups`, next to the extras. For example, `nvidia/llama-embed-nemotron-8b` needs flash attention and an old version of transformers:

```python
ModelMeta(
    name="nvidia/llama-embed-nemotron-8b",
    extra_requirements_groups=["flash_attention", "transformers==4.51.0"],
    ...
)
```

If it is not installed, loading the model shows the command to install it: `pip install mteb[flash_attention] "transformers==4.51.0"`.

Packages that limit the version of these also go there instead of in `pyproject.toml`, for example `pylate>=1.3.1`, which needs an older sentence-transformers: all extras have to be installable together.

For other packages, use an existing extra where there is one (e.g. `einops`) and otherwise add one, named after the package. Don't add an extra for a single model: the ones in `pyproject.toml` that are empty (e.g. `nvembed`) are only kept for backward compatibility.

### Local Model Verification using mock tasks

If you want to quickly check that your model supports the tasks compatible with its modalities and protocols and integrates correctly with the benchmarking pipeline, you can use the local verification helper `mock_run`. Mock tasks run locally, execute very quickly, and do not download large datasets.

To run the local verification:

=== "Python"
    ```python
    import mteb

    # Load your new model
    model = mteb.get_model("your_model_name")

    # This will run the mock test tasks compatible with your model's modalities and protocols to verify your new model implementation
    results = mteb.mock_run(model)

    print(results.all_passed)  # whether the model passed every check
    print(results.to_markdown())  # the same report the CLI writes to disk
    ```

    `results` maps each mock task name to its status:

    | Value | Meaning |
    | --- | --- |
    | `TaskResult` | the task ran successfully |
    | `TaskError` | the task failed, the `exception` attribute contains the reason (tasks failing due to a missing optional dependency are reported as skipped) |
    | `None` | the task is not compatible with the model's modalities or protocols |

    ```python
    results["MockRetrievalTask"]  # the status of a single mock task
    results.task_results  # the full {task name: status} mapping
    ```

=== "CLI"
    ```bash
    mteb mock-run -m your_model_name
    ```

    This prints a results summary table to the terminal and saves the markdown file `mteb_mock_run_results.md` in the directory you ran the command from.

### Common review issues

??? tip "Check these before you open a PR"

    - **Availability**: The model must be public, as open weights or through a public API, and have a model card or equivalent that describes it.
    - **Dependencies**: Keep them minimal. They must be installable from PyPI and declared as a [requirement group](#adding-model-dependencies), with minimum versions of `transformers` or `sentence-transformers` if needed.
    - **Wrapper**: Reuse an existing wrapper where possible, see [Using a custom implementation](#using-a-custom-implementation).
    - **Settings**: Use the authors' pooling, normalization, prompts, similarity function and maximum length, and explain any deviation in the PR. Don't tune settings per task.
    - **Credentials**: Don't take them as loader arguments, as these are saved with the results.
    - **Metadata**: Fill the fields as described in [`ModelMeta`][mteb.models.model_meta.ModelMeta].
    - **Scores**: If the model has published scores, report yours next to them, with a task for each modality the model supports. If you change an existing model in a way that can change its scores, say so in the PR.

### Submitting your model as a PR

When submitting your model as a PR, please copy and paste the following checklist into the pull request message:

```markdown
- [ ] I have filled out the ModelMeta object to the extent possible
- [ ] I have ensured that my model can be loaded using
  - [ ] `mteb.get_model(model_name, revision)` and
  - [ ] `mteb.get_model_meta(model_name, revision)`
- [ ] I have tested the implementation works on a representative set of tasks.
- [ ] The model is public, i.e., is available either as an API or the weights are publicly available to download
- [ ] I reproduced results from the original paper (if applicable) on at least one benchmark, and I am including the results in the PR description.
```
