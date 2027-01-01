"""This script contains functions that are used to get an overview of the MTEB benchmark."""

from __future__ import annotations

import difflib
import logging
import warnings
from collections import Counter, defaultdict
from typing import TYPE_CHECKING, Any

import pandas as pd

from mteb._log_once import LogOnce
from mteb._reject_str import _reject_str
from mteb.abstasks import (
    AbsTask,
)
from mteb.filter_tasks import filter_tasks
from mteb.languages import LanguageScripts

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from mteb.abstasks.task_metadata import TaskCategory, TaskDomain, TaskType
    from mteb.types import Modalities

logger = logging.getLogger(__name__)
log_once = LogOnce(logger)


# Create task registry
def _gather_tasks() -> tuple[type[AbsTask], ...]:
    from mteb import tasks

    return tuple(
        t
        for t in tasks.__dict__.values()
        if isinstance(t, type) and issubclass(t, AbsTask)
    )


def _create_name_to_task_mapping(
    tasks: Sequence[type[AbsTask]],
) -> dict[str, type[AbsTask]]:
    metadata_names = {}
    for cls in tasks:
        if cls.metadata.name in metadata_names:
            raise ValueError(
                f"Duplicate task name found: {cls.metadata.name}. Please make sure that all task names are unique."
            )
        metadata_names[cls.metadata.name] = cls
    return metadata_names


def _create_similar_tasks(tasks: Iterable[type[AbsTask]]) -> dict[str, list[str]]:
    """Create a dictionary of similar tasks.

    Returns:
        Dict with key is parent task and value is list of similar tasks.
    """
    similar_tasks = defaultdict(list)
    for task in tasks:
        if task.metadata.adapted_from:
            for similar_task in task.metadata.adapted_from:
                similar_tasks[similar_task].append(task.metadata.name)
        if task.metadata.superseded_by:
            similar_tasks[task.metadata.superseded_by].append(task.metadata.name)
    return similar_tasks


TASK_LIST = _gather_tasks()
_TASKS_REGISTRY = _create_name_to_task_mapping(TASK_LIST)
_SIMILAR_TASKS = _create_similar_tasks(TASK_LIST)


_DEFAULT_PROPRIETIES = (
    "name",
    "type",
    "languages",
    "domains",
    "license",
    "modalities",
)


class MTEBTasks(tuple[AbsTask, ...]):
    """A tuple of tasks with additional methods to get an overview of the tasks."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "MTEBTasks" + super().__repr__()

    @staticmethod
    def _extract_property_from_task(task: AbsTask, property_name: str) -> Any:  # noqa: ANN401 -- returns an arbitrary metadata field
        if hasattr(task, property_name):
            return getattr(task, property_name)
        if hasattr(task.metadata, property_name):
            return getattr(task.metadata, property_name)
        raise KeyError("Property neither in Task attribute or in task metadata.")

    @property
    def languages(self) -> set[str]:
        """All languages from tasks."""
        langs: set[str] = set()
        for task in self:
            for lg in task.languages:
                langs.add(lg)
        return langs

    def count_languages(self) -> Counter[str]:
        """Summarize count of all languages from tasks

        Returns:
            Counter with language as key and count as value.
        """
        langs = []
        for task in self:
            langs.extend(task.languages)
        return Counter(langs)

    def to_markdown(
        self,
        properties: Sequence[str] = _DEFAULT_PROPRIETIES,
        limit_n_entries: int | None = 3,
    ) -> str:
        """Generate markdown table with tasks summary

        Args:
            properties: list of metadata to summarize from a Task class.
            limit_n_entries: Limit the number of entries for cell values, e.g. number of languages and domains. Will use "..." to indicate that
                there are more entries.

        Returns:
            string with a markdown table.
        """
        _reject_str(properties=properties)

        def _limit_entries_in_cell_inner(cell: Any) -> Any:  # noqa: ANN401 -- arbitrary dataframe cell
            if isinstance(cell, list | set):
                return self._limit_entries_in_cell(cell, limit_n_entries)
            return cell

        markdown_table = "| Task" + "".join([f"| {p}  " for p in properties]) + "|\n"
        _head_sep = "| ---" * (len(properties) + 1) + " |\n"
        markdown_table += _head_sep
        for task in self:
            markdown_table += f"| {task.metadata.name} "
            markdown_table += "".join(
                [
                    f"| {_limit_entries_in_cell_inner(self._extract_property_from_task(task, p))} "
                    for p in properties
                ]
            )
            markdown_table += " |\n"
        return markdown_table

    def to_dataframe(
        self,
        properties: Sequence[str] = _DEFAULT_PROPRIETIES,
    ) -> pd.DataFrame:
        """Generate pandas DataFrame with tasks summary

        Args:
            properties: list of metadata to summarize from a Task class.

        Returns:
            pandas DataFrame.
        """
        _reject_str(properties=properties)
        if not self:
            return pd.DataFrame(columns=list(dict.fromkeys(properties)))
        data = []
        for task in self:
            data.append(
                {p: self._extract_property_from_task(task, p) for p in properties}
            )
        return pd.DataFrame(data)

    @staticmethod
    def _limit_entries_in_cell(
        cell: list[Any] | set[Any], limit_n_entries: int | None = 3
    ) -> str:
        if limit_n_entries and len(cell) > limit_n_entries:
            opening, ending = ("[", "]") if isinstance(cell, list) else ("{", "}")
            cell = sorted(cell)
            # the entries are sorted into a list, so its brackets are swapped for those of the cell
            return opening + str(cell[:limit_n_entries])[1:-1] + ", ..." + ending
        return str(cell)

    def to_latex(
        self,
        properties: Sequence[str] = _DEFAULT_PROPRIETIES,
        group_indices: Sequence[str] | None = ("type", "name"),
        include_citation_in_name: bool = True,
        limit_n_entries: int | None = 3,
    ) -> str:
        """Generate a LaTeX table of the tasks.

        Args:
            properties: list of metadata to summarize from a Task class.
            group_indices: list of properties to group the table by.
            include_citation_in_name: Whether to include the citation in the name.
            limit_n_entries: Limit the number of entries for cell values, e.g. number of languages and domains. Will use "..." to indicate that
                there are more entries.

        Returns:
            string with a LaTeX table.
        """
        _reject_str(properties=properties)
        df = self.to_dataframe(properties)
        escapes = str.maketrans(
            {char: "\\" + char for char in "&%$#_{}"}
            | {
                "\\": r"\textbackslash{}",
                "~": r"\textasciitilde{}",
                "^": r"\textasciicircum{}",
            }
        )

        def _format_cell(value: object) -> object:
            if isinstance(value, list | set):
                value = self._limit_entries_in_cell(value, limit_n_entries)
            return value.translate(escapes) if isinstance(value, str) else value

        for column in df.columns:
            df[column] = df[column].map(_format_cell)

        # Append citations after escaping the data so the LaTeX commands stay intact.
        if include_citation_in_name and "name" in properties:
            citations = pd.Series(
                [task.metadata.intext_citation() for task in self], index=df.index
            )
            df["name"] = df["name"] + " " + citations

        if group_indices:
            keys = (
                [group_indices]
                if isinstance(group_indices, str)
                else list(group_indices)
            )
            df = df.set_index(keys)
            df.index.names = [key.translate(escapes) for key in keys]

        df = df.rename(columns=lambda name: name.translate(escapes))
        return df.to_latex(escape=False)


def _warn_if_beta(task: AbsTask) -> None:
    if task.metadata.is_beta:
        warnings.warn(
            f"The task '{task.metadata.name}' is currently in beta. "
            "The dataset and its scores may change. Use the scores with caution.",
            stacklevel=3,
        )


def get_tasks(  # noqa: PLR0913, PLR0917
    tasks: Sequence[str] | None = None,
    languages: Sequence[str] | None = None,
    script: Sequence[str] | None = None,
    domains: Sequence[TaskDomain] | None = None,
    task_types: Sequence[TaskType] | None = None,
    categories: Sequence[TaskCategory] | None = None,
    exclude_superseded: bool = True,
    eval_splits: Sequence[str] | None = None,
    exclusive_language_filter: bool = False,
    modalities: Sequence[Modalities] | None = None,
    exclusive_modality_filter: bool = False,
    exclude_aggregate: bool = False,
    exclude_private: bool = True,
    *,
    exclude_beta: bool = True,
) -> MTEBTasks:
    """Get a list of tasks based on the specified filters.

    Args:
        tasks: A list of task names to include. If None, all tasks which pass the filters are included. If passed, other filters are ignored.
        languages: A list of languages either specified as 3 letter languages codes (ISO 639-3, e.g. "eng") or as script languages codes e.g.
            "eng-Latn". For multilingual tasks this will also remove languages that are not in the specified list.
        script: A list of script codes (ISO 15924 codes, e.g. "Latn"). If None, all scripts are included. For multilingual tasks this will also remove scripts
            that are not in the specified list.
        domains: A list of task domains, e.g. "Legal", "Medical", "Fiction".
        task_types: A list of task types, e.g. "Classification" or "Retrieval". If None, all tasks are included.
        categories: A list of task categories these include "t2t" (text to text), "t2i" (text to image). See TaskMetadata for the full list.
        exclude_superseded: A boolean flag to exclude datasets which are superseded by another.
        eval_splits: A list of evaluation splits to include. If None, all splits are included.
        exclusive_language_filter: Some datasets contains more than one language e.g. for STS22 the subset "de-en" contain eng and deu. If
            exclusive_language_filter is set to False both of these will be kept, but if set to True only those that contains all the languages
            specified will be kept.
        modalities: A list of modalities to include. If None, all modalities are included.
        exclusive_modality_filter: If True, only keep tasks where _all_ filter modalities are included in the
            task's modalities and ALL task modalities are in filter modalities (exact match).
            If False, keep tasks if _any_ of the task's modalities match the filter modalities.
        exclude_aggregate: If True, exclude aggregate tasks. If False, both aggregate and non-aggregate tasks are returned.
        exclude_private: If True (default), exclude private/closed datasets (is_public=False). If False, include both public and private datasets.
        exclude_beta: If True datasets that are in beta are excluded. If False, include both beta and non-beta datasets.

    Returns:
        A list of all initialized tasks objects which pass all of the filters (AND operation).

    Examples:
        >>> get_tasks(languages=["eng", "deu"], script=["Latn"], domains=["Legal"])
        >>> get_tasks(languages=["eng"], script=["Latn"], task_types=["Classification"])
        >>> get_tasks(languages=["eng"], script=["Latn"], task_types=["Clustering"], exclude_superseded=False)
        >>> get_tasks(languages=["eng"], tasks=["WikipediaRetrievalMultilingual"], eval_splits=["test"])
        >>> get_tasks(tasks=["STS22"], languages=["eng"], exclusive_language_filter=True) # don't include multilingual subsets containing English
    """
    _reject_str(
        tasks=tasks, languages=languages, script=script, eval_splits=eval_splits
    )
    # these are read once per task, so a generator would only reach the first one
    languages = None if languages is None else list(languages)
    script = None if script is None else list(script)
    eval_splits = None if eval_splits is None else list(eval_splits)

    # validate up front so the error is not swallowed as a skipped task below
    LanguageScripts.from_languages_and_scripts(languages, script)

    if tasks is not None:
        if domains or task_types or categories:
            logger.warning(
                "When `tasks` is provided, other filters like domains, task_types, and categories are ignored. "
                "If you want to filter a list of tasks, please use `mteb.filter_tasks` instead."
            )
        _tasks = []
        for task in tasks:
            try:
                _tasks.append(
                    get_task(
                        task,
                        languages=languages,
                        script=script,
                        eval_splits=eval_splits,
                        exclusive_language_filter=exclusive_language_filter,
                    )
                )
            except ValueError as e:
                log_once.warning(f"Skipping task '{task}': {e}")
        return MTEBTasks(_tasks)

    tasks_: Sequence[type[AbsTask]] = filter_tasks(
        TASK_LIST,
        languages=languages,
        script=script,
        domains=domains,
        task_types=task_types,
        categories=categories,
        modalities=modalities,
        exclusive_modality_filter=exclusive_modality_filter,
        exclude_superseded=exclude_superseded,
        exclude_aggregate=exclude_aggregate,
        exclude_private=exclude_private,
        exclude_beta=exclude_beta,
    )
    _tasks = []
    for cls in tasks_:
        try:
            filtered = cls().filter_languages(
                languages,
                script,
                exclusive_language_filter=exclusive_language_filter,
            )
            filtered = filtered.filter_eval_splits(eval_splits)
            _warn_if_beta(filtered)
            _tasks.append(filtered)
        except ValueError as e:
            log_once.warning(f"Skipping task '{cls.metadata.name}': {e}")
    return MTEBTasks(_tasks)


_TASK_RENAMES = {"PersianTextTone": "SynPerTextToneClassification"}


def get_task(
    task_name: str,
    languages: Sequence[str] | None = None,
    script: Sequence[str] | None = None,
    eval_splits: Sequence[str] | None = None,
    hf_subsets: Sequence[str] | None = None,
    exclusive_language_filter: bool = False,
) -> AbsTask:
    """Get a task by name.

    Args:
        task_name: The name of the task to fetch.
        languages: A list of languages either specified as 3 letter languages codes (ISO 639-3, e.g. "eng") or as script languages codes e.g.
            "eng-Latn". For multilingual tasks this will also remove languages that are not in the specified list.
        script: A list of script codes (ISO 15924 codes). If None, all scripts are included. For multilingual tasks this will also remove scripts
        eval_splits: A list of evaluation splits to include. If None, all splits are included.
        hf_subsets: A list of Huggingface subsets to evaluate on.
        exclusive_language_filter: Some datasets contains more than one language e.g. for STS22 the subset "de-en" contain eng and deu. If
            exclusive_language_filter is set to False both of these will be kept, but if set to True only those that contains all the languages
            specified will be kept.

    Returns:
        An initialized task object.

    Examples:
        >>> get_task("BornholmBitextMining")
    """
    if task_name in _TASK_RENAMES:
        _task_name = _TASK_RENAMES[task_name]
        msg = f"The task with the given name '{task_name}' has been renamed to '{_task_name}'. To prevent this warning use the new name."
        logger.warning(msg)
        warnings.warn(msg, stacklevel=2)
        task_name = _task_name

    if task_name not in _TASKS_REGISTRY:
        close_matches = difflib.get_close_matches(task_name, _TASKS_REGISTRY.keys())
        if close_matches:
            suggestion = f"KeyError: '{task_name}' not found. Did you mean: '{close_matches[0]}'?"
        else:
            suggestion = (
                f"KeyError: '{task_name}' not found and no similar keys were found."
            )
        raise KeyError(suggestion)
    task = _TASKS_REGISTRY[task_name]()
    if eval_splits:
        task.filter_eval_splits(eval_splits=eval_splits)
    task = task.filter_languages(
        languages,
        script,
        hf_subsets=hf_subsets,
        exclusive_language_filter=exclusive_language_filter,
    )
    _warn_if_beta(task)
    return task
