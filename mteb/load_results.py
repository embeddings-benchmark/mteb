from __future__ import annotations

import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mteb.abstasks.abstask import AbsTask
    from mteb.models.model_meta import ModelMeta
    from mteb.results import BenchmarkResults

if sys.version_info >= (3, 13):
    from warnings import deprecated
else:
    from typing_extensions import deprecated


@deprecated(
    "`load_results` is deprecated and will be removed in future versions. "
    "Please use the `ResultCache`'s `.load_results` method instead."
)
def load_results(
    results_repo: str = "https://github.com/embeddings-benchmark/results",
    download_latest: bool = True,
    models: Iterable[ModelMeta] | Sequence[str] | None = None,
    tasks: Iterable[AbsTask] | Sequence[str] | None = None,
    validate_and_filter: bool = True,
    require_model_meta: bool = True,
    only_main_score: bool = False,
) -> BenchmarkResults:
    """Loads the results from the latest version of the [results](https://github.com/embeddings-benchmark/results) repository.

    The results are cached locally in the MTEB_CACHE directory.
    This directory can be set using the MTEB_CACHE environment variable or defaults to "~/.cache/mteb".

    Args:
        results_repo: The URL of the results repository on GitHub. Defaults to "https://github.com/embeddings-benchmark/results".
        download_latest: If True it will update the existing version of the results cache. Defaults to True.
        models: A list of model names to load the results for. If None it loads the results for all models. Defaults to None.
        tasks: A list of task names to load the results for. If None it loads the results for all tasks. Defaults to None.
        require_model_meta: If True it will ignore results that do not have a model_meta.json file. Defaults to True. If false it will
            extract the model name and revision from the path.
        validate_and_filter: If True it will validate that the results object for the task contains the correct splits and filter out
            splits from the results object that are not default in the task metadata. Defaults to True.
        only_main_score: If True, only the main score will be loaded.

    Returns:
        A BenchmarkResults object containing the results for the specified models and tasks.
    """
    from mteb.cache import LoadExperimentEnum, ResultCache

    cache = ResultCache()
    if download_latest:
        cache.download_from_remote(remote=results_repo, download_latest=download_latest)
    return cache.load_results(
        models=models,
        tasks=tasks,
        validate_and_filter=validate_and_filter,
        require_model_meta=require_model_meta,
        only_main_score=only_main_score,
        load_experiments=LoadExperimentEnum.NO_EXPERIMENTS,
    )
