---
title: "Run the Evaluation"
icon: lucide/drafting-compass
---

# Running the Evaluation

This section contains documentation related to the runtime of the evaluation. How to pass arguments to the encoder, saving outputs and similar.

## Simple Example

Evaluating models in `mteb` typically takes the simple form:

=== "Python"
    ```python
    import mteb

    model = mteb.get_model("sentence-transformers/static-similarity-mrl-multilingual-v1")
    tasks = mteb.get_tasks(tasks=["MultiHateClassification"], languages=["ita", "dan"])

    results = mteb.evaluate(model, tasks=tasks)
    ```
=== "CLI"
    ```bash
    mteb evaluate -t MultiHateClassification \
      -m sentence-transformers/static-similarity-mrl-multilingual-v1 \
      -l ita dan
    ```

!!! info "Compatibility with SentenceTransformers"
    `mteb` is designed to be compatible with `sentence-transformers` so you can also directly pass a `SentenceTransformer` or `CrossEncoder` to `mteb.evaluate`.

## Specifying the cache

By default `mteb` with save the results in cache folder located at `~/.cache/mteb`, however if you want to save the results in a specific folder you
can specify it as follows:

```python
cache = mteb.ResultCache(cache_path="~/.cache/mteb")
results = mteb.evaluate(model, tasks=tasks, cache=cache)
```

If you don't wish to run model which results already exist on the leaderboard you can download these simply by running:

```python
cache.download_from_remote()
results = mteb.evaluate(model, tasks=tasks, cache=cache)
```

### Tracking Carbon Emissions

`mteb` allows for easy tracking of carbon emission eq. using `codecarbon`. You simply need to install `mteb[codecarbon]` and enable co2 tracking:

=== "Python"
    ```python
    results = mteb.evaluate(model, tasks=tasks, co2_tracker=True)
    ```
=== "CLI"
    ```bash
    mteb evaluate -t NanoArguAnaRetrieval \
      -m sentence-transformers/static-similarity-mrl-multilingual-v1 \
      --co2-tracker
    ```

## Passing in `encode` arguments

To pass in arguments to the model's `encode` function, you can use the encode keyword arguments (`encode_kwargs`):

```python
mteb.evaluate(model, tasks, encode_kwargs={"batch_size": 32})
```

### Running SentenceTransformer model with prompts

Prompts can be passed to the SentenceTransformer model using the `prompts` parameter. The following code shows how to use prompts with SentenceTransformer:

```python
from sentence_transformers import SentenceTransformer


model = SentenceTransformer(
    "intfloat/multilingual-e5-small",
    prompts={"query": "Query:", "document": "Passage:"},
)
results = mteb.evaluate(model, tasks=tasks)
```

In prompts the key can be:

1. Prompt types (`passage`, `query`) - they will be used in reranking and retrieval tasks
2. Task type - these prompts will be used in all tasks of the given type
   1. `BitextMining`
   2. `Classification`
   3. `MultilabelClassification`
   4. `Clustering`
   5. `PairClassification`
   6. `Reranking`
   7. `Retrieval`
   8. `STS`
   9. `Summarization`
   10. `InstructionRetrieval`
3. Pair of task type and prompt type like `Retrieval-query` - these prompts will be used in all Retrieval tasks
4. Task name - these prompts will be used in the specific task
5. Pair of task name and prompt type like `NFCorpus-query` - these prompts will be used in the specific task


## Saving predictions

To save the predictions from a task simply set the `prediction_folder`:

=== "Python"
    ```python
    # ...
    results = mteb.evaluate(
        model,
        task,
        prediction_folder="model_predictions",
    )
    ```

=== "CLI"
    ```bash
    mteb evaluate -t NanoArguAnaRetrieval \
      -m sentence-transformers/static-similarity-mrl-multilingual-v1 \
      --prediction-folder predictions
    ```

The file will now be saved to `"{prediction_folder}/{task_name}_predictions.json"` and contain the rankings for each query along with the model name and revision of the model that produced the result.

## Speeding up Evaluations

See [speeding up evaluations](speeding_up_evaluation.md), e.g. to run a model on several GPUs.
