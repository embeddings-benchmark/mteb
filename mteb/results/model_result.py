from __future__ import annotations

import json
import logging
import tempfile
import warnings
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import huggingface_hub
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError, field_serializer, field_validator

from mteb._hf_integration.eval_result_model import (
    HFEvalResult,
    HFEvalResultDataset,
    HFEvalResults,
    HFEvalResultSource,
)
from mteb.benchmarks import Benchmark
from mteb.models.model_implementations import MODEL_REGISTRY
from mteb.models.model_meta import (
    ModelMeta,
    _has_meaningful_value,
    _serialize_experiment_kwargs_to_name,
)

from .task_result import TaskError, TaskResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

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


def _aggregate_and_pivot(
    df: pd.DataFrame,
    columns: list[str],
    aggregation_level: Literal["subset", "split", "task", "language"],
    output_format: Literal["wide", "long"],
    aggregation_fn: Callable[[list[Score]], Any] | str | None,
) -> pd.DataFrame:
    if aggregation_fn is None and aggregation_level != "subset":
        # A (split, subset) without a result has a NaN score. Mask the rest of
        # its task (its split, for "split") too, so the task gets NaN instead
        # of the mean of the scores it has and a language mean skips it, like
        # the leaderboard tables (#5101).
        task_keys = (
            ["task_name", "split"] if aggregation_level == "split" else ["task_name"]
        )
        incomplete = (
            df["score"]
            .isna()
            .groupby(
                [df[c] for c in [*columns, *task_keys]], dropna=False, observed=True
            )
            .transform("any")
        )
        df = df.assign(score=df["score"].mask(incomplete))

    if aggregation_level == "subset":
        index_columns = ["task_name", "split", "subset"]

    elif aggregation_level == "split":
        index_columns = ["task_name", "split"]

    elif aggregation_level == "task":
        extra = ["is_public"] if "is_public" in df.columns else []
        index_columns = ["task_name"] + extra

    elif aggregation_level == "language":
        index_columns = ["language"]
        # a subset can list a language twice (e.g. MLQA "eng-eng"); count it once
        df = df.assign(
            language=df["language"].map(
                lambda c: list(dict.fromkeys(c)) if isinstance(c, list) else c
            )
        )
        df = df.explode("language").reset_index(
            drop=True
        )  # each language in its own row before aggregation

    # perform aggregation
    # Pass "mean" string rather than np.mean to avoid a pandas FutureWarning:
    aggregation_fn_pandas = "mean" if aggregation_fn is None else aggregation_fn

    if aggregation_level == "language":
        # Aggregate within each task first, so tasks with more splits or subsets
        # don't weigh more in a language's score.
        df = (
            df.groupby(
                columns + index_columns + ["task_name"], dropna=False, observed=True
            )
            .agg(score=("score", aggregation_fn_pandas))
            .reset_index()
        )

    if output_format == "wide":
        # Not pivot_table: it drops rows and columns where every score is NaN,
        # which would remove partly evaluated models and tasks from the table.
        result = (
            df.groupby(index_columns + columns, dropna=False, observed=True)["score"]  # noqa: PD010
            .agg(aggregation_fn_pandas)
            .unstack(columns)
            .reset_index()
        )
        if (
            "model_revision" in columns
            and result.columns.get_level_values("model_revision").hasnans
        ):
            # Rebuild the column index so tuple lookups can use None for a revision.
            result.columns = pd.MultiIndex.from_frame(
                result.columns.to_frame(index=False)
            )
        return result
    if output_format == "long":
        return (
            df.groupby(columns + index_columns, dropna=False, observed=True)
            .agg(score=("score", aggregation_fn_pandas))
            .reset_index()
        )
    raise ValueError(
        f"Unknown output_format {output_format!r}, expected 'wide' or 'long'."
    )


class ModelResult(BaseModel):
    """Task results and errors for one model and experiment."""

    model_meta: ModelMeta
    task_results: list[TaskResult]
    exceptions: list[TaskError] | None = None

    @staticmethod
    def _from_result_dict(data: dict[str, Any]) -> ModelMeta:
        """Read a metadata snapshot without resolving an executable loader."""
        # Empty settings in older caches (e.g. model_kwargs={}) are default runs.
        kwargs = {
            k: v
            for k, v in (data.get("experiment_kwargs") or {}).items()
            if _has_meaningful_value(v)
        }
        loader = data.get("loader")
        data = {
            **data,
            "loader": loader if callable(loader) else None,
            "experiment_kwargs": kwargs or None,
        }
        try:
            return ModelMeta.model_validate(data)
        except ValidationError as exc:
            # Historical results predate required fields and current language codes.
            # Only tolerate errors outside the fields used for grouping runs.
            if any(
                error["loc"][0] in {"revision", "embed_dim", "experiment_kwargs"}
                for error in exc.errors()
            ) or not isinstance(data.get("name"), str):
                raise
            return ModelMeta.model_construct(**data)

    @field_validator("model_meta", mode="before")
    @classmethod
    def _load_model_meta(cls, meta: ModelMeta | dict[str, Any]) -> ModelMeta:
        if isinstance(meta, dict):
            meta = cls._from_result_dict(
                {**meta, "loader": ModelMeta._resolve_loader_name(meta.get("loader"))}
            )
        if isinstance(meta, ModelMeta) and meta.name is None:
            return meta.model_copy(update={"name": "no_model_name/available"})
        return meta

    @field_serializer("model_meta", when_used="json")
    @staticmethod
    def _serialize_meta(meta: ModelMeta) -> dict[str, Any]:
        """Preserve cached loader names and omit executable loaders."""
        loader = meta.loader if isinstance(meta.loader, str) else None
        return meta.model_copy(update={"loader": loader}).model_dump(
            mode="json", fallback=str
        )

    @property
    def model_name(self) -> str:
        """Name of the evaluated model."""
        return cast("str", self.model_meta.name)

    @property
    def model_revision(self) -> str | None:
        """Revision used for this run."""
        return self.model_meta.revision

    @property
    def experiment_name(self) -> str | None:
        """Experiment identifier derived from the run metadata."""
        return self.model_meta.experiment_name

    def __repr__(self) -> str:
        n_entries = len(self.task_results)
        return (
            f"ModelResult(model_name='{self.model_name}', model_revision='{self.model_revision}', "
            f"{'experiment_name=' + self.experiment_name + ', ' if self.experiment_name else ''}"
            f"task_results=[...](#{n_entries}), ...)"
        )

    def _experiment_kwargs(self) -> dict[str, Any] | None:
        """This result's experiment kwargs, with the changed model_type/embed_dim/output_dtypes folded in."""
        mm = self.model_meta
        if mm is None or not mm.experiment_kwargs:
            return None
        # Historical model_meta.json may predate the meaningful-value
        # filter in ModelMeta.load_model() (e.g. model_kwargs={}
        exp_kwargs = {
            k: v for k, v in mm.experiment_kwargs.items() if _has_meaningful_value(v)
        }
        if not exp_kwargs:
            return None
        default_meta = MODEL_REGISTRY.get(self.model_name)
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

    def _long_columns(self) -> dict[str, list[Any]] | None:
        """Flatten this model's task results into long-format columns. None when there are no scores.

        Used by `BenchmarkResults._build_pl_df`.
        """
        from mteb.benchmarks._create_table import _training_datasets_cached

        trained_on_tasks = _training_datasets_cached(self.model_name) or frozenset()
        cols: dict[str, list[Any]] = {
            key: []
            for key in (
                "task_name",
                "split",
                "language",
                "subset",
                "score",
                "is_public",
                "trained_on",
            )
        }
        for task_result in self.task_results:
            task_cols = task_result._long_columns(
                trained_on=task_result.task_name in trained_on_tasks
            )
            for key, values in task_cols.items():
                cols[key] += values
        n = len(cols["task_name"])
        if not n:
            return None
        exp_kwargs = self._experiment_kwargs()
        experiment_id = (
            self.experiment_name
            or _serialize_experiment_kwargs_to_name(exp_kwargs)
            or ""
        )
        experiments_json = json.dumps(exp_kwargs) if exp_kwargs else None
        cols["model_name"] = [self.model_name] * n
        cols["model_revision"] = [self.model_revision] * n
        cols["experiments"] = [experiments_json] * n
        cols["_experiment_id"] = [experiment_id] * n
        return cols

    @classmethod
    def from_validated(cls, **data: Any) -> ModelResult:
        """Create a ModelResult from validated data.

        Args:
            data: The validated data.
        """
        data["task_results"] = [
            TaskResult.from_validated(**res) for res in data["task_results"]
        ]
        return cls.model_validate(data)

    def _filter_tasks(
        self,
        task_names: list[str] | None = None,
        *,
        languages: list[str] | None = None,
        domains: list[TaskDomain] | None = None,
        task_types: list[TaskType] | None = None,
        modalities: list[Modalities] | None = None,
        is_public: bool | None = None,
    ) -> ModelResult:
        new_task_results = []
        for task_result in self.task_results:
            if (task_names is not None) and (task_result.task_name not in task_names):
                continue
            if languages is not None:
                task_languages = task_result.languages
                if not any(lang in task_languages for lang in languages):
                    continue
            if domains is not None:
                task_domains = task_result.domains
                if not any(domain in task_domains for domain in domains):
                    continue
            if (task_types is not None) and (task_result.task_type not in task_types):
                continue
            if modalities is not None:
                task_modalities = task_result.modalities
                if not any(modality in task_modalities for modality in modalities):
                    continue
            if (is_public is not None) and (task_result.is_public is not is_public):
                continue
            new_task_results.append(task_result)
        return self.model_copy(update={"task_results": new_task_results})

    def select_tasks(self, tasks: Iterable[AbsTask]) -> ModelResult:
        """Select tasks from the ModelResult based on a list of AbsTask objects.

        Args:
            tasks: A sequence of AbsTask objects to select from the ModelResult.
                Repeated tasks retain the split and subset pairs from each selection.
        """
        task_selections: dict[str, list[AbsTask]] = defaultdict(list)
        for task in tasks:
            task_selections[task.metadata.name].append(task)

        new_task_results = [
            task_res.validate_and_filter_scores(task_selections[task_res.task_name])
            for task_res in self.task_results
            if task_res.task_name in task_selections
        ]
        return self.model_copy(update={"task_results": new_task_results})

    @overload
    def _get_scores(
        self,
        *,
        splits: list[SplitName] | None = None,
        languages: list[ISOLanguage | ISOLanguageScript] | None = None,
        scripts: list[ISOLanguageScript] | None = None,
        getter: Callable[[ScoresDict], Score] | None = None,
        aggregation: Callable[[list[Score]], Any] | None = None,
        output_format: Literal["wide"] = "wide",
    ) -> dict[str, float]: ...

    @overload
    def _get_scores(
        self,
        *,
        splits: list[SplitName] | None = None,
        languages: list[ISOLanguage | ISOLanguageScript] | None = None,
        scripts: list[ISOLanguageScript] | None = None,
        getter: Callable[[ScoresDict], Score] | None = None,
        aggregation: Callable[[list[Score]], Any] | None = None,
        output_format: Literal["long"] = "long",
    ) -> list[dict[str, str | float | None]]: ...

    def _get_scores(
        self,
        *,
        splits: list[SplitName] | None = None,
        languages: list[ISOLanguage | ISOLanguageScript] | None = None,
        scripts: list[ISOLanguageScript] | None = None,
        getter: Callable[[ScoresDict], Score] | None = None,
        aggregation: Callable[[list[Score]], Any] | None = None,
        output_format: Literal["wide", "long"] = "wide",
    ) -> dict[str, float] | list[dict[str, str | float | None]]:
        if (getter is not None) or (aggregation is not None) or (scripts is not None):
            use_fast = False
            getter = (
                getter if getter is not None else lambda scores: scores["main_score"]
            )
            aggregation = aggregation if aggregation is not None else np.mean
        else:
            use_fast = True
        aggregation = cast("Callable[[list[Score]], Any]", aggregation)
        getter = cast("Callable[[ScoresDict], Score]", getter)

        if output_format == "wide":
            scores = {}
            for res in self.task_results:
                try:
                    if use_fast:
                        scores[res.task_name] = res._get_score_fast(
                            splits=splits,
                            languages=languages,
                        )
                    else:
                        scores[res.task_name] = res.get_score(
                            splits=splits,
                            languages=languages,
                            aggregation=aggregation,
                            getter=getter,
                            scripts=scripts,
                        )
                except Exception as e:
                    warnings.warn(
                        f"Couldn't get scores for {res.task_name} due to {e}.",
                        stacklevel=2,
                    )
            return scores
        if output_format == "long":
            entries = []
            for task_res in self.task_results:
                try:
                    if use_fast:
                        score = task_res._get_score_fast(
                            splits=splits,
                            languages=languages,
                        )
                    else:
                        score = task_res.get_score(
                            splits=splits,
                            languages=languages,
                            aggregation=aggregation,
                            getter=getter,
                            scripts=scripts,
                        )
                    entry = dict(
                        model_name=self.model_name,
                        model_revision=self.model_revision,
                        task_name=task_res.task_name,
                        score=score,
                        mteb_version=task_res.mteb_version,
                        dataset_revision=task_res.dataset_revision,
                        evaluation_time=task_res.evaluation_time,
                        kg_co2_emissions=task_res.kg_co2_emissions,
                    )
                    entries.append(entry)
                except Exception as e:
                    warnings.warn(
                        f"Couldn't get scores for {task_res.task_name} due to {e}.",
                        stacklevel=2,
                    )
            return entries
        raise ValueError(
            f"Unknown output_format {output_format!r}, expected 'wide' or 'long'."
        )

    def _get_score_for_table(self) -> list[dict[str, str | float | list[str] | None]]:
        scores_data: list[dict[str, str | float | list[str] | None]] = []
        model_name = self.model_name
        for task_result in self.task_results:
            task_name = task_result.task_name
            for split, scores_list in task_result.scores.items():
                for score_item in scores_list:
                    row = {
                        "model_name": model_name,
                        "model_revision": self.model_revision,
                        "task_name": task_name,
                        "split": split,
                        "language": score_item.get("languages", ["Unknown"]),
                        "subset": score_item.get("hf_subset", "default"),
                        "score": score_item.get("main_score", None),
                    }
                    scores_data.append(row)

        return scores_data

    def to_dataframe(
        self,
        aggregation_level: Literal["subset", "split", "task"] = "task",
        aggregation_fn: Callable[[list[Score]], Any] | str | None = None,
        include_model_revision: bool = False,
        format: Literal["wide", "long"] = "wide",  # noqa: A002  # public API, renaming would break callers
    ) -> pd.DataFrame:
        """Get a DataFrame with the scores for all models and tasks.

        The DataFrame will have the following columns in addition to the metadata columns:

        - model_name: The name of the model.
        - task_name: The name of the task.
        - score: The main score of the model on the task.

        In addition, the DataFrame can have the following columns depending on the aggregation level:

        - split: The split of the task. E.g. "test", "train", "validation".
        - subset: The subset of the task. E.g. "en", "fr-en".

        Afterwards, the DataFrame will be aggregated according to the aggregation method and pivoted to either a wide format.

        Args:
            aggregation_level: The aggregation to use. Can be one of:
                - "subset"/None: No aggregation will be done. The DataFrame will have one row per model, task, split and subset.
                - "split": Aggregates the scores by split. The DataFrame will have one row per model, task and split.
                - "task": Aggregates the scores by task. The DataFrame will have one row per model and task.
            aggregation_fn: The function to use for aggregation. If None, the mean will be used, and a task (or a
                split for "split") with a missing score is NaN instead of the mean of the scores it has. A score is
                missing when it is NaN, like the splits and subsets that `select_tasks` adds for results that
                don't have them.
            include_model_revision: If True, the model revision will be included in the DataFrame. If False, it will be excluded.
            format: The format of the DataFrame. Can be one of:
                - "wide": The DataFrame will be of shape (number of tasks, number of models). Scores will be in the cells.
                - "long": The DataFrame will of length (number of tasks * number of model). Scores will be in columns.

        Returns:
            A DataFrame with the scores for all models and tasks.
        """
        scores_data = self._get_score_for_table()

        if not scores_data:
            msg = "No scores data available. Returning empty DataFrame."
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)
            return pd.DataFrame()

        # Create DataFrame
        df = pd.DataFrame(scores_data)

        _columns = ["model_name"]
        if include_model_revision is False:
            df = df.drop(columns=["model_revision"])
        else:
            _columns.append("model_revision")

        return _aggregate_and_pivot(
            df,
            columns=_columns,
            aggregation_level=aggregation_level,
            output_format=format,
            aggregation_fn=aggregation_fn,
        )

    def __hash__(self) -> int:
        return id(self)

    def __iter__(self) -> Iterator[TaskResult]:  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        return iter(self.task_results)

    def __getitem__(self, index: int) -> TaskResult:
        return self.task_results[index]

    def __len__(self) -> int:
        return len(self.task_results)

    @property
    def languages(self) -> list[str]:
        """All languages in the model results.

        Returns:
            A list of languages in the model results.
        """
        langs = []
        for task_res in self.task_results:
            langs.extend(task_res.languages)
        return list(set(langs))

    @property
    def domains(self) -> list[str]:
        """All domains in the model results.

        Returns:
            A list of domains in the model results.

        """
        ds = []
        for task_res in self.task_results:
            ds.extend(task_res.domains)
        return list(set(ds))

    @property
    def task_types(self) -> list[str]:
        """All task types in the model results.

        Returns:
            A list of task types in the model results.
        """
        return list({task_res.task_type for task_res in self.task_results})

    @property
    def task_names(self) -> list[str]:
        """All task names in the model results.

        Returns:
            A list of task names in the model results.
        """
        return [task_res.task_name for task_res in self.task_results]

    @property
    def modalities(self) -> list[Modalities]:
        """All modalities in the task results.

        Returns:
            A list of modalities in the task results.
        """
        mods: list[Modalities] = []
        for task_res in self.task_results:
            mods.extend(task_res.modalities)
        if not mods:
            mods = ["text"]
        return list(set(mods))

    def to_disk(self, path: Path) -> None:
        """Save ModelResult to disk as JSON.

        Args:
            path: The path to the file to save.
        """
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def from_disk(cls, path: Path) -> ModelResult:
        """Load ModelResult from disk.

        Args:
            path: The path to the JSON file to load.

        Returns:
            The loaded ModelResult object.
        """
        return cls.model_validate_json(path.read_bytes())

    def _write_hf_results(
        self,
        path: Path,
        *,
        user: str | None = None,
        benchmark: Benchmark | Sequence[Benchmark] | None = None,
        raise_error: bool = False,
    ) -> None:
        benchmark_results: list[tuple[Benchmark, HFEvalResult]] = []
        if benchmark is not None:
            benchmarks = [benchmark] if isinstance(benchmark, Benchmark) else benchmark
            for cur_benchmark in benchmarks:
                if cur_benchmark.benchmark_hf_repo is None:
                    raise ValueError(
                        f"`benchmark_hf_repo` must be set on {cur_benchmark.name} to push its results to the hub."
                    )
                try:
                    benchmark_score = cur_benchmark._get_model_score(self).get(
                        "Mean(Task)"
                    )
                except ValueError:
                    if raise_error:
                        raise
                    benchmark_score = None
                if benchmark_score is None:
                    logger.warning(
                        f"Model {self.model_name} have missing scores on {cur_benchmark.name}. Skipping it"
                    )
                    continue
                benchmark_results.append(
                    (
                        cur_benchmark,
                        HFEvalResult(
                            dataset=HFEvalResultDataset(
                                id=cur_benchmark.benchmark_hf_repo,
                                task_id=cur_benchmark.name,
                                revision="1",
                            ),
                            value=round(benchmark_score * 100, 5),
                            date=None,
                            notes="Obtained using MTEB",
                            source=HFEvalResultSource(
                                url="https://github.com/embeddings-benchmark/mteb/",
                                user=user,
                                name="Obtained using MTEB",
                            ),
                        ),
                    )
                )

        for task_result in self.task_results:
            task_results = task_result._to_hf_benchmark_result(user)
            if not task_results:
                continue
            with (path / f"{task_result.task_name}.yaml").open(
                "w", encoding="utf-8"
            ) as f:
                f.write(task_results.to_yaml())

        for cur_benchmark, benchmark_result in benchmark_results:
            if cur_benchmark.name is None:
                raise ValueError(f"Benchmark {cur_benchmark} doesn't have name.")
            with (path / f"{cur_benchmark.name}.yaml").open("w", encoding="utf-8") as f:
                f.write(HFEvalResults.model_validate([benchmark_result]).to_yaml())

    def push_model_results(
        self,
        user: str | None = None,
        *,
        benchmark: Benchmark | Sequence[Benchmark] | None = None,
        create_pr: bool = False,
        raise_error: bool = False,
    ) -> None:
        """Push the model results to the Hugging Face Hub.

        Args:
            user: The user or organization of results source.
            benchmark: Whether to push the benchmark results.
            create_pr: Whether to create a pull request
            raise_error: Whether to push results if model have missing scores.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            self._write_hf_results(
                path, user=user, benchmark=benchmark, raise_error=raise_error
            )
            if not any(path.iterdir()):
                logger.warning("No scores to upload for %s", self.model_name)
                return
            huggingface_hub.upload_folder(
                repo_id=self.model_name,
                repo_type="model",
                path_in_repo=".eval_results",
                folder_path=path,
                commit_message=f"Add evaluation results for model {self.model_name} revision {self.model_revision}",
                create_pr=create_pr,
            )


def _join_model_parts(model_results: Iterable[ModelResult]) -> dict[str, ModelResult]:
    """Combine the parts of each model and experiment into one `ModelResult`.

    `BenchmarkResults.join_revisions` returns one `ModelResult` per revision, so a
    model whose task results were kept from several revisions comes back in parts.

    Returns:
        The combined results, keyed by model name for default runs and by
        `"<model name> (<experiment name>)"` for experiments.
    """
    joined: dict[tuple[str, str | None], ModelResult] = {}
    for part in model_results:
        key = (part.model_name, part.experiment_name)
        previous = joined.get(key)
        joined[key] = (
            part
            if previous is None
            else previous.model_copy(
                update={"task_results": previous.task_results + part.task_results}
            )
        )

    # Reserve default run names before assigning experiment display labels.
    labeled = {
        name: result
        for (name, experiment), result in joined.items()
        if experiment is None
    }
    for (model_name, experiment_name), result in joined.items():
        if experiment_name is None:
            continue
        name = result.model_meta.model_name_with_experiment or model_name
        if name in labeled:
            base = f"{model_name} ({experiment_name})"
            name = base
            suffix = 2
            while name in labeled:
                name = f"{base} [{suffix}]"
                suffix += 1
        labeled[name] = result
    return labeled
