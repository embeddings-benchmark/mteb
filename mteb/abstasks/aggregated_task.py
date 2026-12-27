from __future__ import annotations

import datetime
import logging
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.results.task_result import TaskResult

from .abstask import AbsTask

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from datasets import Dataset, DatasetDict

    from mteb.models.models_protocols import MTEBModels
    from mteb.timing import TimingStack
    from mteb.types import EncodeKwargs, HFSubset, ScoresDict
    from mteb.types.statistics import DescriptiveStatistics

    from .aggregate_task_metadata import AggregateTaskMetadata

logger = logging.getLogger(__name__)


class AbsTaskAggregate(AbsTask):
    """Abstract class for aggregate tasks."""

    metadata: AggregateTaskMetadata  # ty: ignore[incompatible-mutable-override]
    superseded_by: None | str = None
    hf_subset = "default"  # since there is no subset we use the "default" naming scheme

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self.tasks = self.metadata.tasks
        self.taskname_to_task = {task.metadata.name: task for task in self.tasks}

    @property
    def _previous_results_model_meta(self) -> dict[str, Any] | None:
        """First stage of each reranked subtask, so that the cache can tell their averages apart."""
        first_stages = {}
        for name, task in self.taskname_to_task.items():
            first_stage = getattr(task, "_previous_results_model_meta", None)
            if first_stage:
                first_stages[name] = first_stage
        return first_stages or None

    def task_results_to_scores(
        self, task_results: list[TaskResult]
    ) -> dict[str, Mapping[HFSubset, ScoresDict]]:
        """The function that aggregated scores. Can be redefined to allow for custom aggregations.

        Args:
            task_results: List of TaskResult objects from the individual tasks.

        Returns:
            A dictionary with the aggregated scores.
        """
        scores: dict[str, Mapping[HFSubset, ScoresDict]] = {}
        subsets = (
            self.metadata.eval_langs.keys()
            if isinstance(self.metadata.eval_langs, dict)
            else None
        )
        eval_langs = (
            self.metadata.eval_langs.values()
            if isinstance(self.metadata.eval_langs, dict)
            else [self.metadata.eval_langs]
        )

        valid_task_results = [
            tr for tr in task_results if tr.task_name in self.taskname_to_task
        ]

        provided_task_names = {tr.task_name for tr in valid_task_results}
        missing_tasks = set(self.taskname_to_task.keys()) - provided_task_names
        is_missing = len(missing_tasks) > 0
        if is_missing:
            logger.info(
                f"Missing task results for required tasks: {missing_tasks}. Setting evaluation to None."
            )

        for split in self.metadata.eval_splits:
            main_scores = []
            if not is_missing:
                for task_res in valid_task_results:
                    for langs in eval_langs:
                        main_scores.append(
                            task_res._get_score_fast(
                                languages=[lang.split("-")[0] for lang in langs],
                                splits=[split],
                                subsets=subsets,
                            )
                        )
                main_score = np.mean(main_scores)
            else:
                main_score = None
            scores[split] = {
                "default": {
                    self.metadata.main_score: main_score,
                    "main_score": main_score,
                }
            }
        return scores

    def combine_task_results(self, task_results: list[TaskResult]) -> TaskResult:
        """Combined the task results for using `task_results_to_scores`.

        Do not redefine this function if you want to implement a custom aggregation. Instead, redefine `task_results_to_scores`.

        Args:
            task_results: List of TaskResult objects from the individual tasks.

        Returns:
            A TaskResult object for the aggregate task.
        """
        eval_times = [
            tr.evaluation_time for tr in task_results if tr.evaluation_time is not None
        ]
        if len(eval_times) != len(task_results):
            logger.info(
                f"Loaded results does not include runtime. Therefore evaluation of {self.metadata.name} "
                "can't be computed. Setting it to None."
            )
            eval_time = np.nan
        else:
            eval_time = sum(eval_times)

        kg_co2_emissions_ = [
            tr.kg_co2_emissions
            for tr in task_results
            if tr.kg_co2_emissions is not None
        ]
        if len(kg_co2_emissions_) != len(task_results):
            logger.info(
                f"Loaded results does not include co2-eq emissions. Therefore evaluation of {self.metadata.name} "
                "can't be computed. Setting it to None."
            )
            kg_co2_emissions = np.nan
        else:
            kg_co2_emissions = sum(kg_co2_emissions_)

        scores = self.task_results_to_scores(task_results)
        first_stages = self._previous_results_model_meta
        if first_stages:
            scores = {
                split: {
                    subset: {**score, "previous_results_model_meta": first_stages}
                    for subset, score in split_scores.items()
                }
                for split, split_scores in scores.items()
            }

        task_res = TaskResult.from_task_results(
            self,
            scores=scores,
            evaluation_time=eval_time,
            kg_co2_emissions=kg_co2_emissions,
            date=datetime.datetime.now(tz=datetime.UTC),
        )
        mteb_versions = {tr.mteb_version for tr in task_results}
        if len(mteb_versions) != 1:
            msg = f"All tasks of {self.metadata.name} is not run using the same version. different versions found are: {mteb_versions}"
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)
        task_res.mteb_version = TaskResult._compute_top_level_mteb_version(
            task_res.scores
        )
        return task_res

    def evaluate(
        self,
        model: MTEBModels,
        split: str = "test",
        subsets_to_run: list[HFSubset] | None = None,
        *,
        encode_kwargs: EncodeKwargs,
        prediction_folder: Path | None = None,
        **kwargs: Any,
    ) -> dict[HFSubset, ScoresDict]:
        """Evaluate the model on the aggregate task. This function is not implemented for aggregate tasks."""
        # TODO: If we refactor the runner to at least have a subfunction mteb.run_task(model, task) we could use that here
        raise NotImplementedError(
            "Aggregate tasks can't be evaluated directly. Instead run it using the MTEB class."
        )

    def _evaluate_subset(
        self,
        model: MTEBModels,
        data_split: DatasetDict | Dataset,
        *,
        encode_kwargs: EncodeKwargs,
        hf_split: str,
        hf_subset: str,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> ScoresDict:
        raise NotImplementedError(
            "Aggregate tasks does not implement a _evaluate_subset. Instead use the individual tasks."
        )

    def _calculate_descriptive_statistics_from_split(
        self,
        split: str,
        *,
        hf_subset: str | None = None,
        compute_overall: bool = False,
        num_proc: int | None = None,
    ) -> DescriptiveStatistics:
        raise NotImplementedError(
            "Aggregate tasks does not implement a _calculate_metrics_from_split. Instead use the individual tasks."
        )

    @property
    def is_aggregate(self) -> bool:
        """Overrides the is_aggregate method on AbsTask"""
        return True
