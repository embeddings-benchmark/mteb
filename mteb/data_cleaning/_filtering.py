"""The machinery that applies a filter of `mteb.data_cleaning` to a task.

A filter is a `_CleaningFilter`, pairing a name with the `KeepRowsFn` that decides which rows survive. The primitives
here work on a single `datasets.Dataset` and know nothing about task types; `_filter_task_rows` then walks a task's
subsets and splits, dispatching to `_retrieval` for the parts that differ there. Each public filter lives in a module
of its own, e.g. `_duplicates` and `_content_size`.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import re
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,  # noqa: TC003
)
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
from datasets import Dataset, DatasetDict

from mteb._content_hashes import MODALITY_HASH_FNS
from mteb._set_seed import _set_seed
from mteb.abstasks.aggregated_task import AbsTaskAggregate
from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.sts import AbsTaskSTS

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from mteb.abstasks.abstask import AbsTask
    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import HFSubset, Modalities

logger = logging.getLogger(__name__)

T = TypeVar("T", bound="AbsTask")

Normalization = Callable[[str], str]
"""Rewrites a text into the form a filter compares it in.

The default only strips surrounding whitespace. Pass your own to ignore more, e.g. case or punctuation.

Only text is normalized. Images, audio and video are compared by an exact hash of their content, so a re-encoded
or rescaled copy of a sample does not currently match the original.
"""


def _strip_whitespace(text: str) -> str:
    """Ignore surrounding whitespace, so that texts must otherwise be identical to match. The default."""
    return text.strip()


KeepRowsFn = Callable[[Iterable[tuple[Any, ...]], Collection[bytes]], list[int]]
"""Given the content of each row and the reference row keys, return the (ascending) indices of the rows to keep.

A row arrives as one tuple holding the content of each compared column: text as a normalized string, and images,
audio and video as a hash of their content, or as they are for a filter that measures rows rather than comparing
them. The rows are passed as a lazy iterable and may only be consumed once, so that filtering a large corpus does
not require holding all of its content in memory at the same time.

The reference keys are those of `_CleaningFilter.reference_splits`, which `_filters_by_subset` binds before any
rows are read; every other call passes none. A filter that does not compare against other splits ignores them.
"""


@dataclass(frozen=True)
class _CleaningFilter:
    """What a filter removes, and what that means for the relevance judgements of a retrieval task.

    Grouping these keeps them from drifting apart: `removes_duplicates` is only sound because `keep_fn` drops a row
    for being identical to a kept one, which is what lets a retrieval task hand the removed row's judgements over.

    Attributes:
        name: The filter's name, used in messages and in the name of the cleaned task.
        keep_fn: Decides which rows survive, given the comparable content of each.
        removes_duplicates: Whether a row is removed for being identical to a kept one. When it is, a retrieval
            task moves the removed row's relevance judgements to the row it duplicated, so that deduplication
            costs no query its positives. A filter that removes rows on their own merit must leave this False.
        modalities: The modalities the filter applies to, or None for every one. The content columns of any
            other modality are left out of what `keep_fn` sees.
        compares_rows: Whether `keep_fn` compares rows with each other, which it does by the hash of their
            images, audio and video. A filter that measures each row on its own sees them as they are instead.
        reference_splits: The splits the other splits are compared against, e.g. the train split a leaked sample
            also appears in. `keep_fn` then takes their row keys as its second argument, and they are left alone.
        pools_subsets: Whether the reference splits of every subset are pooled, rather than each subset being
            compared against its own.
        label_column: A column whose label `keep_fn` needs alongside the content, appended to each row.
    """

    name: str
    keep_fn: KeepRowsFn
    removes_duplicates: bool = False
    modalities: frozenset[Modalities] | None = None
    compares_rows: bool = True
    reference_splits: tuple[str, ...] = ()
    pools_subsets: bool = False
    label_column: str | None = None


_SUPPORTED_MODALITIES: frozenset[str] = frozenset(MODALITY_HASH_FNS)
"""The modalities a filter can compare, i.e. those the descriptive statistics know how to hash."""


def _normalize(value: object, normalization: Normalization) -> str:
    """Apply `normalization` to a value read from a column, treating a missing text as an empty one."""
    return normalization(value) if isinstance(value, str) else ""


def _label_text(value: object) -> str:
    """A label as the text a filter compares it by, empty when the sample carries none.

    A list of labels is read as a set, so that the same labels in another order are the same annotation. A `NaN`,
    which is how a numeric column holds a missing value, counts as no label rather than as one reading "nan".
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, list | tuple):
        return repr(sorted({_label_text(label) for label in value})) if value else ""
    return str(value).strip()


def _row_key(row: tuple[str, ...]) -> bytes:
    """A compact key identifying a row by the comparable content of its columns.

    Hashing rather than keeping the content itself makes the memory used while deduplicating proportional to the
    number of rows instead of to the size of the corpus, which matters for the larger retrieval datasets. Each
    value is length-prefixed so that a row cannot collide with a differently split one, e.g. `("a", "b")` and
    `("ab", "")`.
    """
    digest = hashlib.blake2b(digest_size=16)
    for value in row:
        encoded = value.encode()
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.digest()


def _content_readers(
    dataset: Dataset,
    col_modalities: Mapping[str, Modalities],
    *,
    normalization: Normalization,
    hash_non_text: bool,
    num_proc: int | None,
    label_column: str | None = None,
) -> list[Callable[[], Iterable[Any]]]:
    """One reader per compared column, each returning that column's content when called.

    Hashing images, audio or video is expensive, so it happens once here and the result is reused every time the
    rows are read. Text, and non-text content that is not hashed, stays lazy, so a large corpus is never held in
    memory at once. A `label_column` is read last, as the text of each label rather than as content.
    """
    readers: list[Callable[[], Iterable[Any]]] = []
    for column, modality in col_modalities.items():
        if modality == "text":

            def _read_text(column: str = column) -> Iterable[str]:
                return (_normalize(value, normalization) for value in dataset[column])

            readers.append(_read_text)
        elif hash_non_text:
            hashes = MODALITY_HASH_FNS[modality](dataset[column], max_workers=num_proc)

            def _read_hashes(hashes: list[str] = hashes) -> Iterable[str]:
                return hashes

            readers.append(_read_hashes)
        else:

            def _read_column(column: str = column) -> Iterator[Any]:
                yield from dataset[column]

            readers.append(_read_column)

    if label_column is not None:

        def _read_labels(column: str = label_column) -> Iterable[str]:
            return (_label_text(value) for value in dataset[column])

        readers.append(_read_labels)
    return readers


def _iter_row_content(
    readers: Sequence[Callable[[], Iterable[Any]]],
    *,
    columns: Sequence[str] = (),
    symmetric_sides: tuple[list[str], list[str]] | None = None,
) -> Iterator[tuple[Any, ...]]:
    """Iterate the comparable content of each row, one entry per reader.

    When `symmetric_sides` names the two sides of a symmetric task, they are ordered within each row, so that a
    pair and its swap compare equal.
    """
    rows = zip(*(read() for read in readers), strict=True)

    if symmetric_sides is None:
        return rows
    left, right = ([columns.index(c) for c in side] for side in symmetric_sides)
    return (
        tuple(
            value
            for side in sorted(
                (tuple(row[i] for i in left), tuple(row[i] for i in right))
            )
            for value in side
        )
        for row in rows
    )


def _resolve_symmetric_sides(
    task: AbsTask, col_modalities: Mapping[str, Modalities]
) -> tuple[list[str], list[str]] | None:
    """The two sides of a task that mean the same thing when swapped, if they cover the compared columns.

    STS is the only symmetric task type: a similarity does not depend on which sentence comes first, which is why
    it already passes `symmetric=True` when counting unique pairs for its descriptive statistics. Narrowing the
    comparison with `columns=` can leave a side partly selected, in which case swapping them is no longer
    meaningful and the comparison stays order-sensitive.
    """
    if not isinstance(task, AbsTaskSTS):
        return None
    left, right = (
        [column] if isinstance(column, str) else list(column)
        for column in task.column_names
    )
    if set(left) | set(right) != set(col_modalities):
        return None
    return left, right


def _is_grouped(dataset: Dataset, columns: Sequence[str]) -> bool:
    """Whether each row holds a list of values (e.g. the sentences of a cluster) rather than a single one."""
    return isinstance(dataset[0][columns[0]], list)


def _filter_within_row(
    example: dict[str, Any],
    columns: Sequence[str],
    keep_fn: KeepRowsFn,
    normalization: Normalization,
    label_column: str | None,
) -> dict[str, Any]:
    """Apply `keep_fn` inside a single row of a grouped dataset.

    Every other column of the row that is a list of the same length is filtered alongside the compared columns,
    which keeps parallel columns such as the cluster labels aligned with their texts.
    """
    lengths = {len(example[column]) for column in columns}
    if len(lengths) != 1:
        raise ValueError(
            f"The grouped columns {list(columns)} of a row have differing lengths {sorted(lengths)}, "
            "so they cannot be filtered together."
        )
    n_values = lengths.pop()
    keep = keep_fn(
        (
            tuple(
                _label_text(example[column][i])
                if column == label_column
                else _normalize(example[column][i], normalization)
                for column in columns
            )
            for i in range(n_values)
        ),
        (),
    )
    return {
        column: [value[i] for i in keep]
        if isinstance(value, list) and len(value) == n_values
        else value
        for column, value in example.items()
    }


def _count_values(dataset: Dataset, column: str, grouped: bool) -> int:
    if not grouped:
        return len(dataset)
    return sum(len(values) for values in dataset[column])


def _row_keys(
    dataset: Dataset,
    col_modalities: Mapping[str, Modalities],
    *,
    normalization: Normalization,
    num_proc: int | None,
    symmetric_sides: tuple[list[str], list[str]] | None,
) -> set[bytes]:
    """The key of every row of `dataset`, or of every value of a grouped one, as `_apply_row_filter` compares them."""
    columns = list(col_modalities)
    if len(dataset) == 0:
        return set()
    if _is_grouped(dataset, columns):
        return {
            _row_key(tuple(_normalize(value, normalization) for value in values))
            for row in dataset
            for values in zip(*(row[column] for column in columns), strict=True)
        }
    readers = _content_readers(
        dataset,
        col_modalities,
        normalization=normalization,
        hash_non_text=True,
        num_proc=num_proc,
    )
    rows = _iter_row_content(readers, columns=columns, symmetric_sides=symmetric_sides)
    return {_row_key(row) for row in rows}


def _apply_row_filter(
    dataset: Dataset,
    col_modalities: Mapping[str, Modalities],
    cleaning_filter: _CleaningFilter,
    *,
    normalization: Normalization = _strip_whitespace,
    num_proc: int | None = None,
    symmetric_sides: tuple[list[str], list[str]] | None = None,
) -> tuple[Dataset, int]:
    """Filter `dataset` down to the rows that `cleaning_filter` keeps.

    For a regular dataset this drops whole rows. For a grouped dataset -- one where each row holds a list of values,
    as clustering tasks do -- the filter is applied within each row instead, and the parallel columns of that row
    (e.g. the labels) are filtered along with it.

    Args:
        dataset: The dataset to filter.
        col_modalities: The columns to compare, mapped to the modality of their content.
        cleaning_filter: Decides which rows to keep.
        normalization: How to rewrite text before comparing it.
        num_proc: Number of processes to use for hashing and for filtering a grouped dataset.
        symmetric_sides: The two sides to order within each row, for a task where swapping them means the same.

    Returns:
        The filtered dataset and the number of values that were removed.

    Raises:
        ValueError: If a compared column is missing from the dataset, or if a grouped column is not text.
    """
    columns = list(col_modalities)
    if cleaning_filter.label_column is not None:
        columns.append(cleaning_filter.label_column)
    missing = [column for column in columns if column not in dataset.column_names]
    if missing:
        raise ValueError(
            f"Cannot filter on {missing}: the dataset only has the columns {dataset.column_names}."
        )
    if len(dataset) == 0:
        return dataset, 0

    content_columns = list(col_modalities)
    grouped = _is_grouped(dataset, content_columns)
    before = _count_values(dataset, content_columns[0], grouped)

    if grouped:
        non_text = sorted(
            column for column, modality in col_modalities.items() if modality != "text"
        )
        if non_text:
            raise ValueError(
                f"The columns {non_text} hold a list per row, which is only supported for text."
            )
        filtered = dataset.map(
            _filter_within_row,
            fn_kwargs={
                "columns": columns,
                "keep_fn": cleaning_filter.keep_fn,
                "normalization": normalization,
                "label_column": cleaning_filter.label_column,
            },
            num_proc=num_proc,
        )
    else:
        readers = _content_readers(
            dataset,
            col_modalities,
            normalization=normalization,
            hash_non_text=cleaning_filter.compares_rows,
            num_proc=num_proc,
            label_column=cleaning_filter.label_column,
        )
        rows = _iter_row_content(
            readers, columns=content_columns, symmetric_sides=symmetric_sides
        )
        filtered = dataset.select(cleaning_filter.keep_fn(rows, ()))

    return filtered, before - _count_values(filtered, content_columns[0], grouped)


_APPLIED_FILTERS = re.compile(r"^(?P<base>.*?) \((?P<filters>[^()]*)\)$")


def _independent_copy(task: T) -> T:
    """A copy of `task` that shares no mutable state with it.

    `copy.copy` would leave the two pointing at the same list of subsets and the same random number generators, so
    working with one task could reach into the other: narrowing the copy's languages in place would narrow the
    original's, and drawing from one generator would advance the other's sampling.
    """
    cleaned = copy.copy(task)
    cleaned.hf_subsets = list(task.hf_subsets)
    cleaned.rng_state, cleaned.np_rng = _set_seed(task.seed)
    return cleaned


def _derived_task_name(name: str, filter_name: str) -> str:
    """The name a task takes once `filter_name` has been applied to it.

    Cleaning produces a different task, so it gets an id of its own rather than reusing the published one:
    `MassiveIntentClassification` becomes `MassiveIntentClassification (remove_duplicates)`. A second filter
    extends the list rather than nesting, giving
    `MassiveIntentClassification (remove_duplicates, remove_by_text_length)`.
    """
    applied_to = _APPLIED_FILTERS.match(name)
    if applied_to is None:
        return f"{name} ({filter_name})"

    applied = [applied.strip() for applied in applied_to["filters"].split(",")]
    if filter_name not in applied:
        applied.append(filter_name)
    return f"{applied_to['base']} ({', '.join(applied)})"


def _rename_as_cleaned(task: AbsTask, original: TaskMetadata, filter_name: str) -> None:
    """Give `task` a metadata of its own, named after the filter that produced it.

    `metadata` is a class attribute shared by every instance of a task, so this assigns an instance attribute that
    shadows it, leaving the published task and its other instances alone.
    """
    base = _APPLIED_FILTERS.match(original.name)
    task.metadata = original.model_copy(
        update={
            "name": _derived_task_name(original.name, filter_name),
            "adapted_from": [base["base"] if base else original.name],
        }
    )


def _datasets_by_subset(task: AbsTask) -> dict[HFSubset, DatasetDict]:
    """`task.dataset` normalized to a `{subset: {split: Dataset}}` mapping.

    Monolingual tasks store their data as a plain `{split: Dataset}` mapping; that mapping is returned under the
    `"default"` subset. The returned `DatasetDict`s are the task's own, so assigning to them updates the task.
    """
    if task.dataset is None:
        raise ValueError(f"Dataset of task '{task.metadata.name}' is not loaded.")

    first_value = next(iter(task.dataset.values()), None)
    if isinstance(first_value, Dataset):
        return {"default": cast("DatasetDict", task.dataset)}  # ty: ignore[disjoint-cast]
    return task.dataset


def _available_splits(available: Mapping[str, Mapping[str, Any]]) -> str:
    """The splits a task holds, per subset, to name in a message about the ones a filter could not find."""
    return ", ".join(
        f"{subset}: {sorted(splits)}" for subset, splits in available.items()
    )


def _no_split_matched_message(
    task_name: str, available: Mapping[str, Mapping[str, Any]]
) -> str:
    """The message raised when the `splits`/`subsets` given to a filter select nothing."""
    return (
        f"The given splits and subsets do not select any data of '{task_name}'. "
        f"The task has {_available_splits(available)}."
    )


def _resolve_columns(
    task: AbsTask, cleaning_filter: _CleaningFilter, columns: Sequence[str] | None
) -> dict[str, Modalities]:
    """The columns a filter should compare, mapped to the modality of their content."""
    col_modalities = task._get_content_columns()
    if not col_modalities:
        raise NotImplementedError(
            f"`{cleaning_filter.name}` does not know which columns of '{task.metadata.name}' hold its content. Please "
            "open an issue at https://github.com/embeddings-benchmark/mteb/issues so the task can declare them."
        )

    if cleaning_filter.modalities is not None:
        col_modalities = {
            column: modality
            for column, modality in col_modalities.items()
            if modality in cleaning_filter.modalities
        }
        if not col_modalities:
            raise ValueError(
                f"`{cleaning_filter.name}` only applies to {sorted(cleaning_filter.modalities)} content, which "
                f"'{task.metadata.name}' does not have."
            )

    if columns is not None:
        # a column the task does not declare, or that the filter does not apply to, raises a KeyError naming it
        col_modalities = {column: col_modalities[column] for column in columns}

    unsupported = sorted(set(col_modalities.values()) - _SUPPORTED_MODALITIES)
    if unsupported:
        raise NotImplementedError(
            f"`{cleaning_filter.name}` cannot compare the {unsupported} content of '{task.metadata.name}'. Supported "
            f"modalities are {sorted(_SUPPORTED_MODALITIES)}."
        )
    return col_modalities


def _split_containers(task: AbsTask) -> tuple[Mapping[str, Any], bool]:
    """The task's `{subset: {split: data}}` mapping, and whether it was stored without the subset level."""
    if isinstance(task, AbsTaskRetrieval):
        return cast("Mapping[str, Any]", task.dataset), False
    by_subset = _datasets_by_subset(task)
    flat = isinstance(next(iter(cast("Any", task.dataset).values()), None), Dataset)
    return by_subset, flat


def _filters_by_subset(
    cleaning_filter: _CleaningFilter,
    available: Mapping[str, Any],
    col_modalities: Mapping[str, Modalities],
    *,
    normalization: Normalization,
    num_proc: int | None,
    symmetric_sides: tuple[list[str], list[str]] | None,
) -> dict[str, _CleaningFilter | None]:
    """The filter to apply to each subset, bound to the rows it compares that subset against.

    A filter without reference splits applies to every subset as it is. One with them is bound to their row keys,
    read from the subset itself or, when it pools subsets, from all of them at once. A subset holding none of those
    splits maps to None and is left unfiltered.
    """
    if not cleaning_filter.reference_splits:
        return dict.fromkeys(available, cleaning_filter)

    def bind(containers: list[Dataset]) -> _CleaningFilter | None:
        if not containers:
            return None
        keys = {
            key
            for dataset in containers
            for key in _row_keys(
                dataset,
                col_modalities,
                normalization=normalization,
                num_proc=num_proc,
                symmetric_sides=symmetric_sides,
            )
        }
        keep_fn = cleaning_filter.keep_fn
        return replace(
            cleaning_filter,
            keep_fn=lambda rows, _reference: keep_fn(rows, keys),
        )

    def containers_of(splits_data: Mapping[str, Any]) -> list[Dataset]:
        return [
            splits_data[split]
            for split in cleaning_filter.reference_splits
            if split in splits_data
        ]

    if cleaning_filter.pools_subsets:
        pooled = bind(
            [
                dataset
                for splits_data in available.values()
                for dataset in containers_of(splits_data)
            ]
        )
        return dict.fromkeys(available, pooled)
    return {
        subset: bind(containers_of(splits_data))
        for subset, splits_data in available.items()
    }


def _reject_aggregate_task(task: AbsTask) -> None:
    if isinstance(task, AbsTaskAggregate):
        raise NotImplementedError(
            f"'{task.metadata.name}' aggregates other tasks and holds no data of its own. Filter the tasks it "
            "aggregates instead, via its `tasks` attribute."
        )


def _filter_task_rows(
    task: T,
    cleaning_filter: _CleaningFilter,
    *,
    normalization: Normalization = _strip_whitespace,
    columns: Sequence[str] | None = None,
    splits: Sequence[str] | None = None,
    subsets: Sequence[HFSubset] | None = None,
    num_proc: int | None = None,
) -> T:
    """Apply `cleaning_filter` to every selected split of `task`, returning a cleaned copy.

    The task passed in is never changed, not even by loading its data: the copy is made first and the data is
    loaded onto that. The copy holds new containers for any filtered splits; unfiltered splits and subsets may
    still be shared with the input task.


    Args:
        task: The task to filter.
        cleaning_filter: What to remove.
        normalization: How to rewrite text before comparing it.
        columns: The columns to compare. Defaults to every content column of the task.
        splits: The splits to filter. Defaults to every split of the dataset.
        subsets: The Huggingface subsets to filter. Defaults to every loaded subset.
        num_proc: Number of processes to use for loading and filtering the dataset.

    Returns:
        A copy of the task holding the filtered data.

    Raises:
        NotImplementedError: If `task` aggregates other tasks, which hold the data instead, or if `task` is a
            retrieval task and `cleaning_filter` compares against `reference_splits`.
        ValueError: If `task` holds none of the content `cleaning_filter` applies to, or if `splits` and `subsets`
            together match none of the task's splits.
        KeyError: If `columns` names a column the task does not declare.
    """
    from ._retrieval import _filter_retrieval_split

    _reject_aggregate_task(task)
    if isinstance(task, AbsTaskRetrieval) and cleaning_filter.reference_splits:
        raise NotImplementedError(
            f"`{cleaning_filter.name}` does not support `reference_splits` on '{task.metadata.name}': a retrieval "
            "task commonly shares its corpus between splits by design."
        )

    # copy before loading, so that a task whose data is not loaded yet is left that way
    cleaned = _independent_copy(task)
    original = cleaned.metadata
    if not cleaned.data_loaded:
        cleaned.load_data(num_proc=num_proc)
    if isinstance(cleaned, AbsTaskRetrieval):
        # some tasks still load the older corpus/queries layout, which evaluation converts first as well
        cleaned.convert_v1_dataset_format_to_v2(num_proc=num_proc)

    col_modalities = _resolve_columns(cleaned, cleaning_filter, columns)
    # a pair and its swap only need to meet when rows are compared with each other
    symmetric_sides = (
        _resolve_symmetric_sides(cleaned, col_modalities)
        if cleaning_filter.compares_rows
        else None
    )
    is_retrieval = isinstance(cleaned, AbsTaskRetrieval)
    available, flat = _split_containers(cleaned)

    n_removed = 0
    n_filtered_splits = 0
    by_subset: dict[str, Any] = {}
    subset_filters = _filters_by_subset(
        cleaning_filter,
        available,
        col_modalities,
        normalization=normalization,
        num_proc=num_proc,
        symmetric_sides=symmetric_sides,
    )

    for subset, splits_data in available.items():
        new_splits = dict(splits_data)
        subset_filter = subset_filters[subset]
        for split in splits_data:
            if subsets is not None and subset not in subsets:
                continue
            if splits is not None and split not in splits:
                continue
            if subset_filter is None or split in cleaning_filter.reference_splits:
                continue
            if is_retrieval:
                new_splits[split], removed = _filter_retrieval_split(
                    splits_data[split],
                    subset_filter,
                    col_modalities,
                    original,
                    normalization=normalization,
                    num_proc=num_proc,
                )
            else:
                new_splits[split], removed = _apply_row_filter(
                    splits_data[split],
                    col_modalities,
                    subset_filter,
                    normalization=normalization,
                    num_proc=num_proc,
                    symmetric_sides=symmetric_sides,
                )
            n_removed += removed
            n_filtered_splits += 1
        by_subset[subset] = new_splits if is_retrieval else DatasetDict(new_splits)

    if cleaning_filter.reference_splits and not any(subset_filters.values()):
        raise ValueError(
            f"`{cleaning_filter.name}` compares the data against the "
            f"{list(cleaning_filter.reference_splits)} split of '{original.name}', which the task does not have. "
            f"The task has {_available_splits(available)}."
        )
    if n_filtered_splits == 0:
        raise ValueError(_no_split_matched_message(original.name, available))

    cleaned.dataset = by_subset["default"] if flat else by_subset
    if n_removed:
        _rename_as_cleaned(cleaned, original, cleaning_filter.name)
        logger.warning(
            f"`{cleaning_filter.name}` removed {n_removed} samples from '{original.name}' "
            f"(columns={sorted(col_modalities)}). The cleaned task is '{cleaned.metadata.name}', and its scores "
            f"are not comparable to results on '{original.name}'."
        )
    else:
        logger.info(
            f"`{cleaning_filter.name}` removed nothing from '{original.name}' "
            f"(columns={sorted(col_modalities)})."
        )
    return cleaned


def _quantile_cutoffs(
    sizes: Sequence[tuple[float | None, ...]], quantile: float
) -> list[float | None]:
    """The `quantile` of each column's measurable sizes, or None for a column that has none."""
    cutoffs: list[float | None] = []
    for column in zip(*sizes, strict=True):
        measured = [size for size in column if size is not None]
        cutoffs.append(float(np.quantile(measured, quantile)) if measured else None)
    return cutoffs


def _keep_within_bounds(
    rows: Iterable[tuple[Any, ...]],
    reference: Collection[bytes] = (),
    *,
    minimum: float | None,
    maximum: float | None,
    min_quantile: float | None,
    max_quantile: float | None,
    measure_fn: Callable[[Any], float | None],
) -> list[int]:
    """Keep the rows whose values all measure within the bounds, inclusive.

    A bound given as a quantile is read off the rows themselves, per compared column, so it adapts to the data it
    filters: the rows of one split of one subset, or of one side of a retrieval split, as each is filtered on its own.
    Measuring every row first is what a quantile costs; an absolute bound judges each row as it is read.

    Args:
        rows: The content of each row, one tuple per row with one entry per compared column.
        reference: Unused, as each row is measured on its own.
        minimum: The smallest size a value may have, or None for no absolute lower bound.
        maximum: The largest size a value may have, or None for no absolute upper bound.
        min_quantile: The quantile to take the lower bound from, or None.
        max_quantile: The quantile to take the upper bound from, or None.
        measure_fn: The size of a value, or None if it cannot be told, in which case the value is kept.

    Returns:
        The indices of the rows whose values all lie within the bounds.
    """
    if min_quantile is None and max_quantile is None:

        def within_bounds(value: object) -> bool:
            size = measure_fn(value)
            if size is None:
                return True
            return (minimum is None or size >= minimum) and (
                maximum is None or size <= maximum
            )

        return [i for i, row in enumerate(rows) if all(map(within_bounds, row))]

    sizes = [tuple(measure_fn(value) for value in row) for row in rows]
    if not sizes:
        return []
    lower = (
        [minimum] * len(sizes[0])
        if min_quantile is None
        else _quantile_cutoffs(sizes, min_quantile)
    )
    upper = (
        [maximum] * len(sizes[0])
        if max_quantile is None
        else _quantile_cutoffs(sizes, max_quantile)
    )
    return [
        i
        for i, row in enumerate(sizes)
        if all(
            size is None
            or ((low is None or size >= low) and (high is None or size <= high))
            for size, low, high in zip(row, lower, upper, strict=True)
        )
    ]
