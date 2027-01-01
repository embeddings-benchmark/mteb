---
title: "Submit results"
icon: lucide/upload
---

# Submit Results

## Overview

The [`ResultCache`][mteb.cache.result_cache.ResultCache] class manages evaluation results locally and submits them to the [official results repository](https://github.com/embeddings-benchmark/results). Use it to cache results, avoid re-computation, and contribute results back to the community.

If you want to request that a model be evaluated, rather than submitting results that you ran yourself, open an [Evaluation Request](https://github.com/embeddings-benchmark/mteb/issues/new?template=eval_request.yaml) issue.

## Loading Results

For a full guide on loading and working with results — including filtering, dataframe conversion, and benchmark scoring — see [Loading Results](../get_started/usage/loading_results.md).

## Quick Start

Complete example: evaluate, cache, and submit results:

=== "Python"

    ```python
    import mteb

    # 1. Initialize cache
    cache = mteb.ResultCache()

    # 2. Evaluate model
    model_meta = mteb.get_model_meta("sentence-transformers/all-MiniLM-L6-v2")
    task = mteb.get_task("ArguAna")

    mteb.evaluate(model_meta, task, cache=cache)

    # 3. Submit results
    cache.submit_results(model_meta, create_pr=False)  # manual review before pushing
    ```

=== "CLI"

    ```bash
    # 1. Evaluate model
    mteb evaluate -m sentence-transformers/all-MiniLM-L6-v2 -t ArguAna

    # 2. Submit results
    mteb submit-results -m sentence-transformers/all-MiniLM-L6-v2 -t ArguAna  # manual review before pushing
    ```

Only results that the results repository does not have yet are submitted. Results computed on a different dataset revision than those in the repository are skipped with a warning.

## Submitting Results
=== "Manual Submission"
    !!! note Requirements
        Git is required for this action.

    Prepare results without automatically creating a PR:

    === "Python"

        ```python
        submission_info = cache.submit_results(
            models=["sentence-transformers/all-MiniLM-L6-v2"], create_pr=False
        )

        # submit_results logs the manual submission instructions
        print(f"Prepared submission at: {submission_info['path']}")
        ```

    === "CLI"

        ```bash
        # logs the manual submission instructions
        mteb submit-results -m sentence-transformers/all-MiniLM-L6-v2
        ```

=== "Automated Submission"
    !!! note Requirements
        Git, [GitHub CLI](https://cli.github.com) are required for this action. You also need to install the `mteb[github]` extra dependencies and configure GitHub integration by signing in with `gh auth login` or setting up your Git credential helper.

        === "pip"
            ```bash
            pip install mteb[github]
            ```
        === "uv"
            ```bash
            uv pip install mteb[github]
            ```
    Then run your code:

    === "Python"

        ```python
        submission_info = cache.submit_results(
            models=["sentence-transformers/all-MiniLM-L6-v2"],
            create_pr=True,
            message="Add ArguAna results for all-MiniLM-L6-v2",
        )

        if submission_info.get("pr_url"):
            print(f"PR created: {submission_info['pr_url']}")
        ```

    === "CLI"

        ```bash
        mteb submit-results -m sentence-transformers/all-MiniLM-L6-v2 \
            --create-pr \
            --message "Add ArguAna results for all-MiniLM-L6-v2"
        ```

    The message is used as the title of the commit and PR; if omitted, a title listing the submitted models is used.

### Batch Submission

Submit multiple models at once:

=== "Python"

    ```python
    models = [
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
        "BAAI/bge-base-en-v1.5",
    ]

    cache.submit_results(models=models, create_pr=False)
    ```

=== "CLI"

    ```bash
    mteb submit-results -m sentence-transformers/all-MiniLM-L6-v2 \
        sentence-transformers/all-mpnet-base-v2 \
        BAAI/bge-base-en-v1.5

    # without -m, the results of all models are submitted
    mteb submit-results
    ```

You can also restrict the submission to specific tasks with `tasks=[...]` in Python or `-t` in the CLI.

### Submitting Experiments

Results of runs with non-default model keyword arguments (extra keyword arguments to `mteb.get_model(...)`, or `encode_kwargs` other than `batch_size` and `show_progress_bar`, such as `precision`) are saved as experiments in an `experiments/` folder next to the model's results. By default, only the results with default keyword arguments are submitted; if the cache has experiments with results that the repository does not have yet, a warning says so. Use `load_experiments` to submit them as well:

=== "Python"

    ```python
    cache.submit_results(
        models=["sentence-transformers/all-MiniLM-L6-v2"],
        load_experiments="match_name",  # submit all experiments of the model
        create_pr=False,
    )
    ```

=== "CLI"

    ```bash
    mteb submit-results -m sentence-transformers/all-MiniLM-L6-v2 --load-experiments match_name
    ```

`match_name` submits all experiments of the given models. When the models are given as a `ModelMeta`, `match_kwargs` submits only the
results that match its keyword arguments. The PR lists each experiment with its keyword arguments.


### After submission

Once the PR is created your result will now wait for review, we aim for this to take less than a week. To speed up the review please make sure the fill
out the checklist. During the review process we might ask you about suspicious results or ask you to check for potential data leakage.

## API Reference

- [`submit_results()`][mteb.cache.result_cache.ResultCache.submit_results] - Submit results
- [`save_to_cache()`][mteb.cache.result_cache.ResultCache.save_to_cache] - Save evaluation results
- [`load_results()`][mteb.cache.result_cache.ResultCache.load_results] - Load cached results
- [`download_from_remote()`][mteb.cache.result_cache.ResultCache.download_from_remote] - Sync with remote
- [`clear_cache()`][mteb.cache.result_cache.ResultCache.clear_cache] - Clear cache
