from __future__ import annotations

import functools
import json
import logging
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import pandas as pd
import polars as pl
from datasets import Dataset, load_dataset
from pydantic import BaseModel, ConfigDict
from tqdm.auto import tqdm

from mteb._reject_str import _reject_str
from mteb.benchmarks.benchmark import Benchmark
from mteb.models import ModelMeta
from mteb.models.get_model_meta import get_model_metas
from mteb.models.model_implementations import MODEL_REGISTRY
from mteb.models.model_meta import (
    _has_meaningful_value,
    _serialize_experiment_kwargs_to_name,
)

from .model_result import ModelResult, _aggregate_and_pivot, _join_model_parts
from .task_result import _parse_mteb_version_min

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator
    from typing import Self

    import datasets
    from packaging.version import Version

    from mteb.abstasks.abstask import AbsTask
    from mteb.abstasks.task_metadata import (
        TaskDomain,
        TaskType,
    )
    from mteb.types import (
        ISOLanguage,
        ISOLanguageScript,
        Modalities,
        Score,
        ScoresDict,
        SplitName,
    )


logger = logging.getLogger(__name__)

_BENCHMARK_COLUMN = "__benchmark__"


def _build_valid_triples(
    tasks: Sequence[Any], has_split: bool, has_subset: bool
) -> pl.DataFrame:
    """Cross each task's ``eval_splits`` and ``hf_subsets`` into a join table.

    Returned as a polars frame with ``task_name`` plus (when those
    columns exist in the source frame) ``split`` and ``subset``. The
    consumer inner-joins against it to keep only rows whose full triple
    is one the benchmark's tasks actually expect.

    Reads the **instance** ``eval_splits`` / ``hf_subsets`` (not
    ``metadata.*``) so per-benchmark filters apply — e.g. MTEB(eng, v2)
    calls ``filter_languages()`` on MassiveScenarioClassification to
    pin ``hf_subsets`` to just ``["en"]``, but
    ``metadata.hf_subsets`` still lists all six languages and would
    pull every locale's rows into the mean.
    """
    names: list[str] = []
    splits: list[str] = []
    subsets: list[str] = []
    for task in tasks:
        task_splits: Sequence[str | None] = (
            list(task.eval_splits) if task.eval_splits else [None]
        )
        task_subsets: Sequence[str | None] = (
            list(task.hf_subsets) if task.hf_subsets else [None]
        )
        for sp in task_splits:
            for ss in task_subsets:
                names.append(task.metadata.name)
                if sp is not None:
                    splits.append(sp)
                if ss is not None:
                    subsets.append(ss)

    cols: dict[str, list[str]] = {"task_name": names}
    if has_split and len(splits) == len(names):
        cols["split"] = splits
    if has_subset and len(subsets) == len(names):
        cols["subset"] = subsets
    return pl.DataFrame(cols) if names else pl.DataFrame({"task_name": []})


@functools.lru_cache
def _get_cached_model_metas() -> dict[str, str | None]:
    """Cache model metas to avoid repeated calls."""
    return {
        meta.name: meta.revision for meta in get_model_metas() if meta.name is not None
    }


@functools.lru_cache(maxsize=10000)
def _parse_version_cached(version_str: str | None) -> Version | None:
    """Cache version parsing to avoid repeated parsing. A version range is parsed as its lowest version."""
    if version_str is None:
        return None
    try:
        return _parse_mteb_version_min(version_str)
    except TypeError:
        return None


def _experiment_kwargs(model_result: ModelResult) -> dict[str, Any] | None:
    """Experiment kwargs of a model result, with the changed model_type/embed_dim/output_dtypes folded in."""
    mm = model_result.model_meta
    if mm is None or not mm.experiment_kwargs:
        return None
    # Historical model_meta.json may predate the meaningful-value
    # filter in ModelMeta.load_model() (e.g. model_kwargs={}
    exp_kwargs = {
        k: v for k, v in mm.experiment_kwargs.items() if _has_meaningful_value(v)
    }
    if not exp_kwargs:
        return None
    default_meta = MODEL_REGISTRY.get(model_result.model_name)
    for field, value in (
        ("model_type", mm.model_type),
        ("embed_dim", mm.embed_dim),
        ("output_dtypes", mm.output_dtypes),
    ):
        default_value = (
            getattr(default_meta, field) if default_meta is not None else None
        )
        if value != default_value and _has_meaningful_value(value):
            exp_kwargs[field] = value
    return exp_kwargs


class BenchmarkResults(BaseModel):  # noqa: PLR0904
    """Data class to hold the benchmark results of a model.

    Attributes:
        model_results: List of ModelResult objects.
    """

    model_results: list[ModelResult]
    benchmark: Benchmark | Sequence[Benchmark] | None = None
    model_config = ConfigDict(
        protected_namespaces=(),  # to free up the name model_results which is otherwise protected
        arbitrary_types_allowed=True,  # Benchmark is dataclasses.dataclass
    )

    def __repr__(self) -> str:
        n_models = len(self.model_results)
        return f"BenchmarkResults(model_results=[...](#{n_models}))"

    def __hash__(self) -> int:
        return id(self)

    def _filter_tasks(
        self,
        task_names: list[str] | None = None,
        *,
        languages: list[str] | None = None,
        domains: list[TaskDomain] | None = None,
        task_types: list[TaskType] | None = None,
        modalities: list[Modalities] | None = None,
        is_public: bool | None = None,
    ) -> BenchmarkResults:
        # TODO: Same as filter_models
        model_results = [
            res._filter_tasks(
                task_names=task_names,
                languages=languages,
                domains=domains,
                task_types=task_types,
                modalities=modalities,
                is_public=is_public,
            )
            for res in self.model_results
        ]
        return type(self).model_construct(
            model_results=[res for res in model_results if res.task_results]
        )

    def select_tasks(self, tasks: Iterable[AbsTask]) -> BenchmarkResults:
        """Select tasks from the benchmark results.

        Args:
            tasks: List of tasks to select. Can be a list of AbsTask objects or task names.

        Returns:
            A new BenchmarkResults object with the selected tasks.
        """
        new_model_results = [
            model_res.select_tasks(tasks) for model_res in self.model_results
        ]
        return type(self).model_construct(model_results=new_model_results)

    def select_models(
        self,
        names: Sequence[str | ModelMeta],
        revisions: list[str | None] | None = None,
    ) -> BenchmarkResults:
        """Get models by name and revision.

        Args:
            names: List of model names to filter by. Can also be a list of ModelMeta objects. In which case, the revision is ignored.
            revisions: List of model revisions to filter by. If None, all revisions are returned.

        Returns:
            A new BenchmarkResults object with the filtered models.
        """
        _reject_str(names=names)
        models_res = []
        _revisions = revisions if revisions is not None else [None] * len(names)

        name_rev: dict[str, str | None] = {}

        if len(names) != len(_revisions):
            raise ValueError(
                "The length of names and revisions must be the same or revisions must be None."
            )

        for name, revision in zip(names, _revisions, strict=True):
            if isinstance(name, ModelMeta):
                if name.name is None:
                    raise ValueError("name in ModelMeta is None. It must be a string.")
                name_rev[name.name] = name.revision
            else:
                name_rev[name] = revision

        for model_res in self.model_results:
            model_name = model_res.model_name
            revision = model_res.model_revision
            if model_name in name_rev and (
                name_rev[model_name] is None or revision == name_rev[model_name]
            ):
                models_res.append(model_res)

        return type(self).model_construct(
            model_results=models_res, benchmark=self.benchmark
        )

    def _filter_models(
        self,
        model_names: Iterable[str] | None = None,
        *,
        languages: Iterable[str] | None = None,
        open_weights: bool | None = None,
        frameworks: Iterable[str] | None = None,
        n_parameters_range: tuple[int | None, int | None] = (None, None),
        use_instructions: bool | None = None,
        zero_shot_on: list[AbsTask] | None = None,
    ) -> BenchmarkResults:
        # mostly a utility function for the leaderboard app.
        # I would probably move the filtering of the models outside of this call. No need to call get_model_metas inside the filter.
        # interface would then be the same as the get_models function

        model_metas = get_model_metas(
            model_names=model_names,
            languages=languages,
            open_weights=open_weights,
            frameworks=frameworks,
            n_parameters_range=n_parameters_range,
            use_instructions=use_instructions,
            zero_shot_on=zero_shot_on,
        )
        models = {meta.name for meta in model_metas}
        # model_revision_pairs = {(meta.name, meta.revision) for meta in model_metas}
        new_model_results = []
        for model_res in self:
            if model_res.model_name in models:
                new_model_results.append(model_res)

        return type(self).model_construct(
            model_results=new_model_results, benchmark=self.benchmark
        )

    def join_revisions(self) -> BenchmarkResults:
        """Join revisions of the same model.

        Results without scores are ignored. For each model, experiment, and task,
        conflicting results are selected in the following order of priority:
        1) Prefer the main revision defined in the model's ModelMeta object.
        2) Prefer results with a parseable mteb version.
        3) Prefer an explicit revision over a missing revision or "external".
        4) Prefer the latest mteb version. Version ranges are compared by their
           minimum version, so a partially older run does not outrank a run
           evaluated entirely with a newer version.

        Returns:
            A new BenchmarkResults object with the revisions joined.
        """
        # Use an empty string for default runs and restore None after grouping.
        _experiment_sentinel = ""

        records = []
        for model_result in self:
            experiment_name = model_result.experiment_name or _experiment_sentinel
            for task_result in model_result.task_results:
                records.append(
                    dict(
                        model=model_result.model_name,
                        revision=model_result.model_revision,
                        experiment_name=experiment_name,
                        task_name=task_result.task_name,
                        mteb_version=task_result.mteb_version,
                        task_result=task_result,
                        model_meta=model_result.model_meta,
                        has_scores=bool(task_result.scores),
                    )
                )
        if not records:
            return BenchmarkResults.model_construct(
                model_results=[], benchmark=self.benchmark
            )
        task_df = pd.DataFrame.from_records(records)

        # Use cached model metas
        model_to_main_revision = _get_cached_model_metas()
        task_df["main_revision"] = task_df["model"].map(model_to_main_revision)

        # Use cached version parsing
        task_df["mteb_version"] = task_df["mteb_version"].map(_parse_version_cached)

        # Filter out rows without scores first
        task_df = task_df[task_df["has_scores"]]

        # Optimize groupby with vectorized operations
        # Sort by priority: main_revision match, then mteb_version (descending), then revision
        task_df["is_main_revision"] = task_df["revision"] == task_df["main_revision"]

        # Handle None/NA/external revisions
        task_df["revision_clean"] = task_df["revision"].copy()
        task_df.loc[task_df["revision"].isna(), "revision_clean"] = (
            "no_revision_available"
        )
        task_df.loc[task_df["revision"] == "external", "revision_clean"] = (
            "no_revision_available"
        )

        # Create a priority column for sorting
        # Higher priority = better to keep
        # Priority: main_revision (1000), has valid mteb_version (100), has valid revision (10)
        task_df["priority"] = 0
        task_df.loc[task_df["is_main_revision"], "priority"] += 1000
        task_df.loc[task_df["mteb_version"].notna(), "priority"] += 100
        task_df.loc[
            task_df["revision_clean"] != "no_revision_available", "priority"
        ] += 10

        # Sort by priority (desc), mteb_version (desc), and take first per group
        task_df = task_df.sort_values(
            ["model", "experiment_name", "task_name", "priority", "mteb_version"],
            ascending=[True, True, True, False, False],
            na_position="last",
        )

        # Keep the entire winning row, including any missing fields.
        task_df = task_df.drop_duplicates(
            subset=["model", "experiment_name", "task_name"]
        )

        # Reconstruct model results
        model_results = []
        # Group by original revision (+ experiment_name) to maintain deterministic behavior.
        for (model, group_revision, group_experiment_name), group in task_df.groupby(
            ["model", "revision", "experiment_name"], dropna=False
        ):
            # dropna=False keeps a missing revision as NaN; restore None.
            model_revision = group_revision if isinstance(group_revision, str) else None
            model_result = ModelResult.model_construct(
                model_name=model,  # type: ignore[arg-type]
                model_revision=model_revision,
                task_results=list(group["task_result"]),
                experiment_name=group_experiment_name or None,  # type: ignore[arg-type]
                model_meta=group["model_meta"].iloc[0],
            )
            model_results.append(model_result)
        return BenchmarkResults.model_construct(
            model_results=model_results, benchmark=self.benchmark
        )

    def _get_scores(
        self,
        *,
        splits: list[SplitName] | None = None,
        languages: list[ISOLanguage | ISOLanguageScript] | None = None,
        scripts: list[ISOLanguageScript] | None = None,
        getter: Callable[[ScoresDict], Score] | None = None,
        aggregation: Callable[[list[Score]], Any] | None = None,
        output_format: Literal["wide", "long"] = "wide",
    ) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        if output_format == "wide":
            for model_res in self:
                try:
                    model_scores = model_res._get_scores(
                        splits=splits,
                        languages=languages,
                        scripts=scripts,
                        getter=getter,
                        aggregation=aggregation,
                        output_format="wide",
                    )
                    entries.append(
                        {
                            "model": model_res.model_name,
                            "revision": model_res.model_revision,
                            **model_scores,
                        }
                    )
                except Exception as e:
                    warnings.warn(
                        f"Couldn't get scores for {model_res.model_name}({model_res.model_revision}), due to: {e}",
                        stacklevel=2,
                    )
        if output_format == "long":
            for model_res in self:
                try:
                    entries.extend(
                        model_res._get_scores(
                            splits=splits,
                            languages=languages,
                            scripts=scripts,
                            getter=getter,
                            aggregation=aggregation,
                            output_format="long",
                        )
                    )
                except Exception as e:
                    warnings.warn(
                        f"Couldn't get scores for {model_res.model_name}({model_res.model_revision}), due to: {e}",
                        stacklevel=2,
                    )
        return entries

    def to_dataframe(
        self,
        aggregation_level: Literal["subset", "split", "task", "language"] = "task",
        aggregation_fn: Callable[[list[Score]], Any] | None = None,
        include_model_revision: bool = False,
        format: Literal["wide", "long"] = "wide",  # noqa: A002  # public API, renaming would break callers
    ) -> pd.DataFrame:
        """Get a DataFrame with the scores for all models and tasks.

        The DataFrame will have the following columns in addition to the metadata columns:

        - model_name: The name of the model.
        - task_name: The name of the task.
        - score: The main score of the model on the task.
        - experiment_id: When experiments are present, identifies each run in long
          format and adds a column level in wide format. Default runs use an empty string.

        In addition, the DataFrame can have the following columns depending on the aggregation level:

        - split: The split of the task. E.g. "test", "train", "validation".
        - subset: The subset of the task. E.g. "en", "fr-en".

        Afterward, the DataFrame will be aggregated according to the aggregation method and pivoted to either a wide format.

        Args:
            aggregation_level: The aggregation to use. Can be one of:
                - "subset"/None: No aggregation will be done. The DataFrame will have one row per model, task, split and subset.
                - "split": Aggregates the scores by split. The DataFrame will have one row per model, task and split.
                - "task": Aggregates the scores by task. The DataFrame will have one row per model and task.
                - "language": Aggregates the scores by language. The DataFrame will have one row per model and language. Scores are aggregated within each task first, then across tasks, applying the aggregation function at both steps.
            aggregation_fn: The function to use for aggregation. If None, the mean will be used, and a task (or a
                split for "split") with a missing score is NaN instead of the mean of the scores it has. For
                "language", such a task is left out of the mean. A score is missing when it is NaN, like the
                splits and subsets that `select_tasks` adds for results that don't have them.
            include_model_revision: If True, the model revision will be included in the DataFrame. If False, it will be excluded.
                If there are multiple revisions for the same model, they will be joined using the `join_revisions` method.
            format: The format of the DataFrame. Can be one of:
                - "wide": The DataFrame will be of shape (number of tasks, number of models). Scores will be in the cells.
                - "long": The DataFrame will of length (number of tasks * number of model). Scores will be in columns.

        Returns:
            A DataFrame with the scores for all models and tasks.
        """
        df = self._build_pre_agg_df(include_model_revision)
        if df is None:
            msg = "No scores data available. Returning empty DataFrame."
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)
            return pd.DataFrame()

        columns = ["model_name"]
        if include_model_revision:
            columns.append("model_revision")

        if df["_experiment_id"].ne("").any():
            df = df.rename(columns={"_experiment_id": "experiment_id"})
            columns.append("experiment_id")

        result = _aggregate_and_pivot(
            df,
            columns=columns,
            aggregation_level=aggregation_level,
            aggregation_fn=aggregation_fn,
            output_format=format,
        )
        # Cast categorical columns back to object so downstream string ops don't
        # raise "can only concatenate str (not Categorical) to str".
        for col in result.select_dtypes(include="category").columns:
            result[col] = result[col].astype(object)
        return result

    def _build_pre_agg_df(self, include_model_revision: bool) -> pd.DataFrame | None:  # noqa: PLR0914
        """Build the pre-aggregation long DataFrame; returns None when no scores exist."""
        bench_results = self
        if include_model_revision is False:
            bench_results = bench_results.join_revisions()

        # Collect parallel arrays rather than a list of dicts:
        # pd.DataFrame(dict_of_lists) is ~10x faster than pd.DataFrame(list_of_dicts).
        col_model_name: list[Any] = []
        col_model_rev: list[Any] = []
        col_task_name: list[Any] = []
        col_split: list[Any] = []
        col_language: list[Any] = []
        col_subset: list[Any] = []
        col_score: list[Any] = []
        col_experiments: list[Any] = []
        experiment_ids: list[str] = []

        for model_result in bench_results:
            mn = model_result.model_name
            mr = model_result.model_revision
            exp_kwargs = _experiment_kwargs(model_result)
            experiment_id = (
                model_result.experiment_name
                or _serialize_experiment_kwargs_to_name(exp_kwargs)
                or ""
            )
            for task_result in model_result.task_results:
                tn = task_result.task_name
                for split, scores_list in task_result.scores.items():
                    for score_item in scores_list:
                        col_model_name.append(mn)
                        col_model_rev.append(mr)
                        col_task_name.append(tn)
                        col_split.append(split)
                        col_language.append(score_item.get("languages", ["Unknown"]))
                        col_subset.append(score_item.get("hf_subset", "default"))
                        col_score.append(score_item.get("main_score", None))
                        col_experiments.append(exp_kwargs)
                        experiment_ids.append(experiment_id)

        if not col_model_name:
            return None

        df = pd.DataFrame(
            {
                "model_name": col_model_name,
                "model_revision": col_model_rev,
                "task_name": col_task_name,
                "split": col_split,
                "language": col_language,
                "subset": col_subset,
                "score": col_score,
                "experiments": col_experiments,
                "_experiment_id": experiment_ids,
            }
        )
        if include_model_revision is False:
            df = df.drop(columns=["model_revision"])
        # Categorical shrink memory ~4x for high-cardinality string columns.
        for col in ("model_name", "task_name", "split", "subset"):
            if col in df.columns:
                df[col] = df[col].astype("category")

        from mteb.get_tasks import _TASKS_REGISTRY

        unique_tasks = (
            df["task_name"].cat.categories
            if hasattr(df["task_name"], "cat")
            else df["task_name"].unique()
        )
        is_public_map = {
            t: _TASKS_REGISTRY[t].metadata.is_public if t in _TASKS_REGISTRY else True
            for t in unique_tasks
        }
        df["is_public"] = df["task_name"].map(is_public_map)

        from mteb.benchmarks._create_table import _training_datasets_cached

        unique_models = (
            df["model_name"].cat.categories
            if hasattr(df["model_name"], "cat")
            else df["model_name"].unique()
        )
        training_sets: dict[str, frozenset[str]] = {}
        for m in unique_models:
            ts = _training_datasets_cached(m)
            if ts is not None:
                training_sets[m] = ts
        if training_sets:
            df["trained_on"] = [
                tn in training_sets.get(mn, frozenset())
                for mn, tn in zip(df["model_name"], df["task_name"], strict=True)
            ]
        else:
            df["trained_on"] = False

        return df

    def _build_pl_df(self, include_model_revision: bool) -> pl.DataFrame | None:  # noqa: PLR0914
        """Build the same long frame as `_build_pre_agg_df` directly in polars, one compact frame per model.

        The per-task-result and per-model column building live on `TaskResult._long_columns` and
        `ModelResult._long_columns`; this only resolves what needs the task registry / benchmark
        and is shared across the whole run (`is_public`, `trained_on_tasks`, `language_ids`), then
        assembles each model's columns into one compact frame.
        """
        from mteb.benchmarks._create_table import _training_datasets_cached
        from mteb.get_tasks import _TASKS_REGISTRY

        bench_results = self
        if include_model_revision is False:
            bench_results = bench_results.join_revisions()

        pl_long_schema: dict[str, type[pl.DataType]] = {
            "model_name": pl.Categorical,
            "model_revision": pl.Categorical,
            "task_name": pl.Categorical,
            "split": pl.Categorical,
            "language": pl.UInt32,
            "subset": pl.Categorical,
            "score": pl.Float64,
            "experiments": pl.UInt32,
            "_experiment_id": pl.Categorical,
            "is_public": pl.Boolean,
            "trained_on": pl.Boolean,
        }
        is_public: dict[str, bool] = {}
        language_ids: dict[tuple[str, ...], int] = {}
        experiments: list[dict[str, Any] | None] = []
        frames = []
        for model_result in bench_results:
            model_name = model_result.model_name
            exp_kwargs = _experiment_kwargs(model_result)
            experiments.append(exp_kwargs)
            experiment_id = (
                model_result.experiment_name
                or _serialize_experiment_kwargs_to_name(exp_kwargs)
                or ""
            )
            trained_on_tasks = _training_datasets_cached(model_name) or frozenset()

            for task_result in model_result.task_results:
                task_name = task_result.task_name
                if task_name not in is_public:
                    task = _TASKS_REGISTRY.get(task_name)
                    is_public[task_name] = task.metadata.is_public if task else True

            cols = model_result._long_columns(
                task_is_public=is_public,
                trained_on_tasks=trained_on_tasks,
                language_ids=language_ids,
            )
            if cols is None:
                continue
            n = len(cols["task_name"])
            frames.append(
                pl.DataFrame(
                    {
                        "model_name": [model_name] * n,
                        "model_revision": [model_result.model_revision] * n,
                        **cols,
                        "experiments": [len(experiments) - 1] * n,
                        "_experiment_id": [experiment_id] * n,
                    },
                    schema=pl_long_schema,
                )
            )
        if not frames:
            return None
        df = pl.concat(frames)
        # Only a few distinct language lists and experiment kwargs exist: rows hold an id which
        # is expanded in one vectorized step instead of converting a python object per row.
        languages_lookup = pl.Series(
            "language",
            [list(langs) for langs in language_ids],
            dtype=pl.List(pl.String),
        )
        experiments_lookup = pl.Series("experiments", experiments, strict=False)
        df = df.with_columns(
            languages_lookup.gather(df["language"]).alias("language"),
            experiments_lookup.gather(df["experiments"]).alias("experiments"),
            pl.col("score").fill_nan(None),
        )
        if include_model_revision is False:
            df = df.drop("model_revision")
        return df

    def _to_dataset(
        self,
        *,
        include_model_revision: bool = True,
        push_to_hub: bool = False,
        repo_id: str | None = None,
        **push_kwargs: Any,
    ) -> datasets.Dataset:
        """Export benchmark results to a HuggingFace Dataset (parquet-backed).

        The dataset contains one row per model/task/split/subset combination and
        includes an ``is_public`` column derived from task metadata.

        Args:
            include_model_revision: Whether to include the model_revision column.
            push_to_hub: Push the dataset to the HuggingFace Hub.
            repo_id: Hub repository ID. Required when push_to_hub=True.
            **push_kwargs: Forwarded to ``datasets.Dataset.push_to_hub()``
                (e.g. token, private, commit_message).

        Returns:
            A datasets.Dataset with columns: model_name, [model_revision],
            task_name, split, subset, language, score, is_public.
        """
        if push_to_hub and repo_id is None:
            raise ValueError("`repo_id` must be provided when `push_to_hub=True`.")

        pl_df = self._build_pl_df(include_model_revision=include_model_revision)
        if pl_df is None:
            return Dataset.from_dict({})

        dataset = Dataset.from_polars(pl_df)

        if push_to_hub and repo_id is not None:
            dataset.push_to_hub(repo_id, **push_kwargs)

        return dataset

    def get_aggregated_scores(
        self,
    ) -> (
        dict[str, dict[str, float | None]]
        | dict[str, dict[str, dict[str, float | None]]]  # multiple benchmarks
    ):
        """Get aggregated scores for each model.

        When a benchmark is associated with these results, uses
        :meth:`Benchmark.get_score` to compute scores.  Otherwise computes
        the equivalent statistics directly from all task results.

        Returns:
            A dict mapping each model name to a dict with the keys below.
            Results of an experiment are listed separately under
            ``"<model name> (<experiment name>)"``.

            - ``"Mean(Task)"``: mean score across all (benchmark) tasks.
            - ``"Mean(TaskType)"``: mean of per-task-type means.

        Examples:
            >>> bench_results.get_aggregated_scores()
            {
                "model1": {"Mean(Task)": 0.5, "Mean(TaskType)": 0.52},
                "model2": {"Mean(Task)": 0.45, "Mean(TaskType)": 0.48},
            }
        """
        if self.benchmark is not None:
            if isinstance(self.benchmark, Sequence):
                return {b.name: b.get_score(self) for b in self.benchmark}
            return self.benchmark.get_score(self)

        from mteb.benchmarks._benchmark_metrics import (
            _compute_mean_task,
            _compute_mean_task_type,
        )

        return {
            name: {
                "Mean(Task)": _compute_mean_task(model_result.task_results),
                "Mean(TaskType)": _compute_mean_task_type(model_result.task_results),
            }
            for name, model_result in _join_model_parts(self.join_revisions()).items()
        }

    def get_benchmark_result(self) -> pd.DataFrame:
        """Get aggregated scores for each model in the benchmark.

        Uses the benchmark's summary table creation method to compute scores.

        Returns:
            A DataFrame with the aggregated benchmark scores for each model.
        """
        if self.benchmark is None:
            raise ValueError(
                "No benchmark associated with these results (self.benchmark is None). "
                "To get benchmark results, load results with a Benchmark object. "
                "`results = cache.load_results(tasks='MTEB(eng, v2)')`"
            )

        if isinstance(self.benchmark, Sequence):
            raise ValueError("Getting scores for multiple benchmarks is unsupported")

        return self.benchmark._create_summary_table(
            self._to_results_df(self.benchmark.tasks)
        ).df.to_pandas()

    def __iter__(self) -> Iterator[ModelResult]:  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        return iter(self.model_results)

    def __getitem__(self, index: int) -> ModelResult:
        return self.model_results[index]

    def to_dict(self) -> dict[str, Any]:
        """Convert BenchmarkResults to a dictionary."""
        return self.model_dump()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        """Create BenchmarkResults from a dictionary."""
        return cls.model_validate(data)

    def to_disk(self, path: Path | str) -> None:
        """Save the BenchmarkResults to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as out_file:
            out_file.write(self.model_dump_json(indent=2))

    @classmethod
    def from_validated(cls, **data: Any) -> BenchmarkResults:
        """Create BenchmarkResults from validated data.

        Args:
            **data: Arbitrary keyword arguments containing the data.

        Returns:
            An instance of BenchmarkResults.
        """
        model_results = []
        for model_res in data["model_results"]:
            model_results.append(ModelResult.from_validated(**model_res))
        return cls.model_construct(model_results=model_results)

    @classmethod
    def from_disk(cls, path: Path | str) -> Self:
        """Load the BenchmarkResults from a JSON file.

        Args:
            path: Path to the JSON file.

        Returns:
            An instance of BenchmarkResults.
        """
        path = Path(path)
        with path.open(encoding="utf-8") as in_file:
            data = json.loads(in_file.read())
        return cls.from_dict(data)

    def _to_results_df(self, tasks: Iterable[AbsTask] | None = None) -> pl.DataFrame:
        """Return results as a long polars frame (one row per score).

        Revisions are joined and, when ``tasks`` is given, scores are validated and
        filtered against each task's metadata (via :meth:`select_tasks`) so the frame
        matches what the leaderboard renders for that task set.

        Args:
            tasks: Tasks to validate/restrict scores to (e.g. one benchmark's tasks).
                If None, all results are exported as-is (no per-task validation).
        """
        results = self if tasks is None else self.select_tasks(tasks)
        df = (
            results.join_revisions()
            ._to_dataset(include_model_revision=True)
            .to_polars()
        )
        # `to_polars` only returns an iterator of frames when `batched=True`
        if not isinstance(df, pl.DataFrame):
            raise TypeError(f"Expected a polars DataFrame, got {type(df)}")
        return df

    @staticmethod
    def _combine_leaderboard_frames(
        per_benchmark: dict[str, pl.DataFrame],
    ) -> pl.DataFrame:
        """Concatenate per-benchmark frames into one, tagged with ``__benchmark__``.

        Per-benchmark frames are validated differently (split/subset config and NaN
        padding vary by benchmark), so each is tagged rather than merged. Empty frames
        contribute no rows; absent benchmarks are reconstructed as empty on load.
        """
        import polars as pl

        frames = [
            df.with_columns(pl.lit(name).alias(_BENCHMARK_COLUMN))
            for name, df in per_benchmark.items()
            if not df.is_empty()
        ]
        with pl.StringCache():
            return (
                pl.concat(frames, how="vertical_relaxed")
                if frames
                else pl.DataFrame(schema={_BENCHMARK_COLUMN: pl.Utf8})
            )

    @staticmethod
    def save_leaderboard_cache(
        per_benchmark: dict[str, pl.DataFrame], path: Path | str
    ) -> None:
        """Save the per-benchmark leaderboard frames to a single parquet file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        BenchmarkResults._combine_leaderboard_frames(per_benchmark).write_parquet(path)

    @staticmethod
    def load_leaderboard_frame(
        source: str | Path, *, from_hub: bool = False
    ) -> pl.DataFrame:
        """Read the raw combined leaderboard cache parquet — no splitting.

        Args:
            source: Local parquet path, or a HF dataset repo id when ``from_hub=True``.
            from_hub: Load from the HF Hub via ``datasets`` instead of a local path.
        """
        if from_hub:
            return cast(
                "pl.DataFrame", load_dataset(str(source), split="train").to_polars()
            )
        return pl.read_parquet(source)

    @staticmethod
    def load_leaderboard_cache(
        source: str | Path, *, from_hub: bool = False
    ) -> dict[str, pl.DataFrame]:
        """Load and split the leaderboard cache into per-benchmark frames.

        Convenience wrapper for callers that want the historical
        ``{benchmark_name: frame}`` shape in one call. Internally it
        reads the raw combined frame and then routes through the right
        splitter for the on-disk format.
        """
        combined = BenchmarkResults.load_leaderboard_frame(source, from_hub=from_hub)
        return BenchmarkResults.split_leaderboard_frame(combined)

    @staticmethod
    def split_leaderboard_frame(combined: pl.DataFrame) -> dict[str, pl.DataFrame]:
        """Split a combined leaderboard frame into per-benchmark frames."""
        return BenchmarkResults._split_by_benchmark_tasks(combined)

    @staticmethod
    def _split_by_benchmark_tasks(combined: pl.DataFrame) -> dict[str, pl.DataFrame]:
        """Bucket an untagged all-results frame into per-benchmark frames.

        Used when the cache parquet was produced without the
        ``__benchmark__`` tag column. Per benchmark, we build the set of
        valid ``(task_name, split, subset)`` triples — one entry per
        cross of each task's ``eval_splits`` × ``hf_subsets`` — and
        inner-join the combined frame against it. Joining on tuples
        (rather than two independent ``is_in`` filters) keeps the
        membership check honest at the row level: a row only survives
        when its full ``(task, split, subset)`` triple is one a task in
        this benchmark actually expects, not just when the components
        happen to appear in some task's lists.

        Without this gate, off-spec rows (a multilingual task's
        non-English subset, a non-eval split, …) would pass through
        ``_create_summary_table``'s ``group_by(model_name, task_name)
        .mean(score)`` and quietly pull the score around.

        Implementation: 72 sequential joins on the ~8M-row combined
        frame would take ~12s, but polars joins release the GIL during
        compute. Spawning them on a thread pool lets ~6 cores do the
        work in parallel, reducing wall time to ~2s. The per-benchmark
        ``_build_valid_triples`` is pure-Python and cheap; the join is
        the expensive op and it parallelises well.
        """
        from concurrent.futures import ThreadPoolExecutor

        import mteb

        parts: dict[str, pl.DataFrame] = {}
        if "task_name" not in combined.columns or combined.height == 0:
            return parts
        has_split = "split" in combined.columns
        has_subset = "subset" in combined.columns

        def _split_one(bench: Benchmark) -> tuple[str, pl.DataFrame | None]:
            triples = _build_valid_triples(bench.tasks, has_split, has_subset)
            if triples.is_empty():
                return bench.name, None
            join_keys = [
                c for c in ("task_name", "split", "subset") if c in triples.columns
            ]
            sub = combined.join(triples, on=join_keys, how="inner")
            return bench.name, sub if not sub.is_empty() else None

        benches = list(mteb.get_benchmarks())
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="split") as ex:
            for bench_name, sub in tqdm(
                ex.map(_split_one, benches),
                total=len(benches),
                desc="Splitting frame into benchmark subframes",
            ):
                if sub is not None:
                    parts[bench_name] = sub
        return parts

    @property
    def languages(self) -> list[str]:
        """All languages in the benchmark results.

        Returns:
            A list of languages in ISO 639-1 format.
        """
        langs = []
        for model_res in self.model_results:
            langs.extend(model_res.languages)
        return list(set(langs))

    @property
    def domains(self) -> list[str]:
        """All domains in the benchmark results.

        Returns:
            A list of domains in ISO 639-1 format.
        """
        ds = []
        for model_res in self.model_results:
            ds.extend(model_res.domains)
        return list(set(ds))

    @property
    def task_types(self) -> list[str]:
        """All task types in the benchmark results.

        Returns:
            A list of task types.
        """
        ts = []
        for model_res in self.model_results:
            ts.extend(model_res.task_types)
        return list(set(ts))

    @property
    def task_names(self) -> list[str]:
        """All task names in the benchmark results.

        Returns:
            A list of task names.
        """
        names = []
        for model_res in self.model_results:
            names.extend(model_res.task_names)
        return list(set(names))

    @property
    def modalities(self) -> list[str]:
        """All modalities in the benchmark results.

        Returns:
            A list of modalities.
        """
        mod = []
        for model_res in self.model_results:
            mod.extend(model_res.modalities)
        return list(set(mod))

    @property
    def model_names(self) -> list[str]:
        """All model names in the benchmark results.

        Returns:
            A list of model names.
        """
        return [model_res.model_name for model_res in self.model_results]

    @property
    def model_revisions(self) -> list[dict[str, str | None]]:
        """All model revisions in the benchmark results.

        Returns:
            A list of dictionaries with model names and revisions.
        """
        return [
            {"model_name": model_res.model_name, "revision": model_res.model_revision}
            for model_res in self.model_results
        ]
