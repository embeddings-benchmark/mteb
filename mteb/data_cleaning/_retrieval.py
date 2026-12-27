"""Filtering a retrieval task, which has to keep the relevance judgements valid as it removes documents."""

from __future__ import annotations

import logging
import random
from typing import TYPE_CHECKING, Any

from mteb._create_dataloaders import _retrieval_texts
from mteb.abstasks.retrieval import AbsTaskRetrieval, _filter_queries_without_positives
from mteb.types import PromptType

from ._filtering import (
    _content_readers,
    _independent_copy,
    _iter_row_content,
    _normalize,
    _reject_aggregate_task,
    _rename_as_cleaned,
    _row_key,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from datasets import Dataset

    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Modalities

    from ._filtering import Normalization, T, _CleaningFilter

logger = logging.getLogger(__name__)


def sample_retrieval_queries(task: T, *, max_queries: int, seed: int = 42) -> T:
    """Sample up to `max_queries` queries per split and subset, keeping the full corpus.

    Sample without replacement from the queries that evaluation can score. Keep their
    original order, relevance judgements and, for reranking, candidate lists.

    Args:
        task: A retrieval or reranking task.
        max_queries: Positive upper bound on the number of queries in each split.
        seed: Random seed used independently for each split.

    Returns:
        A copy of the task, with the limit and seed in its name if any queries were removed.

    Raises:
        NotImplementedError: If `task` aggregates other tasks. Sample each task in `task.tasks` instead.
        TypeError: If `task` is not a retrieval or reranking task.
        ValueError: If `max_queries` is less than one.
    """
    if max_queries < 1:
        raise ValueError("max_queries must be positive.")
    _reject_aggregate_task(task)
    if not isinstance(task, AbsTaskRetrieval):
        raise TypeError("Expected a retrieval or reranking task.")

    sampled = _independent_copy(task)
    if not sampled.data_loaded:
        sampled.load_data()
    sampled.convert_v1_dataset_format_to_v2(num_proc=None)
    sampled.dataset = {
        subset: splits.copy() for subset, splits in sampled.dataset.items()
    }
    changed = False
    for splits in sampled.dataset.values():
        for split, data in splits.items():
            if len(data["queries"]) <= max_queries:
                continue
            top_ranked = data["top_ranked"]
            judgements, queries = _filter_queries_without_positives(
                data["relevant_docs"], data["queries"], top_ranked
            )
            if len(queries) > max_queries:
                indices = random.Random(seed).sample(range(len(queries)), max_queries)
                queries = queries.select(sorted(indices))
            ids = queries["id"]
            splits[split] = {
                "corpus": data["corpus"],
                "queries": queries,
                "relevant_docs": {qid: judgements[qid] for qid in ids},
                "top_ranked": (
                    {qid: top_ranked[qid] for qid in ids}
                    if top_ranked is not None
                    else None
                ),
            }
            changed = True
    if changed:
        _rename_as_cleaned(
            sampled,
            task.metadata,
            f"sample_retrieval_queries_{max_queries}_seed_{seed}",
        )
    return sampled


def _side_columns(
    dataset: Dataset,
    declared_columns: Mapping[str, Modalities],
    modalities: Sequence[Modalities],
    cleaning_filter: _CleaningFilter,
) -> dict[str, Modalities]:
    """The declared content columns that the model reads from one side of a retrieval split.

    A task declares the union of its content columns, but the corpus and the queries rarely hold the same ones: an
    any-to-any task puts a different modality on each side, e.g. an image corpus searched by text queries. Each side
    is compared on the modalities the task's category gives it, as it is when evaluated, which also passes over a
    column that a side merely carries, such as an empty `text` column next to the images of a corpus. A side left
    without any compared column is not filtered.

    Neither is a side holding a modality that `cleaning_filter` does not apply to: each of its entries is a single input
    combining its modalities, so e.g. a document page whose text is empty still has its image.
    """
    if (
        cleaning_filter.modalities is not None
        and not cleaning_filter.modalities.issuperset(modalities)
    ):
        return {}
    return {
        column: modality
        for column, modality in declared_columns.items()
        if modality in modalities and column in dataset.column_names
    }


def _side_readers(
    dataset: Dataset,
    col_modalities: Mapping[str, Modalities],
    prompt_type: PromptType,
    *,
    normalization: Normalization,
    hash_non_text: bool,
    num_proc: int | None,
) -> list[Callable[[], Iterable[Any]]]:
    """Like `_content_readers`, but reading the text of each entry the way the model reads it.

    A document is its title and text joined, a query carries its instruction, and a conversation is flattened into a
    single string, so that e.g. two conversations are not compared as two missing texts.
    """
    readers = _content_readers(
        dataset,
        {
            column: modality
            for column, modality in col_modalities.items()
            if column != "text"
        },
        normalization=normalization,
        hash_non_text=hash_non_text,
        num_proc=num_proc,
    )
    if "text" in col_modalities:
        texts = _retrieval_texts(dataset, prompt_type)
        readers.append(lambda: (_normalize(text, normalization) for text in texts))
    return readers


def _select_kept_entries(
    dataset: Dataset,
    cleaning_filter: _CleaningFilter,
    col_modalities: Mapping[str, Modalities],
    prompt_type: PromptType,
    *,
    normalization: Normalization,
    num_proc: int | None,
) -> tuple[Dataset, set[str], dict[str, str]]:
    """Apply `cleaning_filter` to a corpus or query dataset.

    Remapping assumes that a filter removing duplicates keeps the *first* entry of each group of equal rows, which
    lets the replacements be collected in a single pass: a removed entry always follows the entry it is remapped
    onto.

    Returns:
        The filtered dataset, the ids it kept, and a mapping from the id of a removed entry to the id of the first
        kept entry with the same content. That mapping is empty unless `cleaning_filter` removes duplicates.
    """
    ids = dataset["id"]
    if not col_modalities:
        return dataset, set(ids), {}

    # built once: reading the rows twice below must not hash the same images or audio twice
    readers = _side_readers(
        dataset,
        col_modalities,
        prompt_type,
        normalization=normalization,
        hash_non_text=cleaning_filter.compares_rows,
        num_proc=num_proc,
    )
    keep = cleaning_filter.keep_fn(_iter_row_content(readers), ())
    kept_ids = {ids[i] for i in keep}

    replacements: dict[str, str] = {}
    if cleaning_filter.removes_duplicates:
        keep_set = set(keep)
        canonical: dict[bytes, str] = {}
        for i, row in enumerate(_iter_row_content(readers)):
            key = _row_key(row)
            if i in keep_set:
                canonical.setdefault(key, ids[i])
            elif (target := canonical.get(key)) is not None:
                replacements[ids[i]] = target

    return dataset.select(keep), kept_ids, replacements


def _filter_retrieval_split(  # noqa: PLR0914
    split_data: RetrievalSplitData,
    cleaning_filter: _CleaningFilter,
    declared_columns: Mapping[str, Modalities],
    metadata: TaskMetadata,
    *,
    normalization: Normalization,
    num_proc: int | None = None,
) -> tuple[RetrievalSplitData, int]:
    """Apply `cleaning_filter` to the corpus and the queries of a single split, keeping the relevance judgements valid.

    A removed document or query that duplicates a kept one hands its relevance judgements over to it when
    `cleaning_filter.removes_duplicates` is set, which is what makes deduplication lossless.

    Args:
        split_data: The corpus, queries, relevance judgements and top-ranked documents of one split.
        cleaning_filter: Decides which documents and queries to keep.
        declared_columns: Every content column the task declares, mapped to its modality. Each of the corpus
            and the queries is compared on those of its own modalities, so the two sides need not match.
        metadata: The task's metadata, whose category gives the modalities of the corpus and of the queries.
        normalization: How to rewrite text before comparing it.
        num_proc: Number of processes to use for hashing non-text content.

    Returns:
        The filtered split and the number of documents and queries that were removed.
    """
    old_corpus, old_queries = split_data["corpus"], split_data["queries"]
    corpus_columns = _side_columns(
        old_corpus,
        declared_columns,
        metadata.get_modalities(prompt_type=PromptType.document),
        cleaning_filter,
    )
    query_columns = _side_columns(
        old_queries,
        declared_columns,
        metadata.get_modalities(prompt_type=PromptType.query),
        cleaning_filter,
    )

    corpus, kept_doc_ids, doc_replacements = _select_kept_entries(
        old_corpus,
        cleaning_filter,
        corpus_columns,
        PromptType.document,
        normalization=normalization,
        num_proc=num_proc,
    )
    queries, kept_query_ids, query_replacements = _select_kept_entries(
        old_queries,
        cleaning_filter,
        query_columns,
        PromptType.query,
        normalization=normalization,
        num_proc=num_proc,
    )

    relevant_docs: dict[str, dict[str, int]] = {}
    had_positive: set[str] = set()
    for query_id, docs in split_data["relevant_docs"].items():
        query_id = query_replacements.get(query_id, query_id)  # noqa: PLW2901
        if query_id not in kept_query_ids:
            continue
        scores = relevant_docs.setdefault(query_id, {})
        if any(score > 0 for score in docs.values()):
            had_positive.add(query_id)
        for doc_id, score in docs.items():
            doc_id = doc_replacements.get(doc_id, doc_id)  # noqa: PLW2901
            if doc_id in kept_doc_ids:
                scores[doc_id] = max(scores.get(doc_id, score), score)

    # a judgement of 0 marks a document as not relevant, so a query that only keeps those lost its positives
    relevant_docs = {
        query_id: scores
        for query_id, scores in relevant_docs.items()
        if query_id not in had_positive or any(score > 0 for score in scores.values())
    }
    filtered_relevant_docs, queries = _filter_queries_without_positives(
        relevant_docs, queries
    )

    top_ranked = split_data["top_ranked"]
    if top_ranked is not None:
        remaining_query_ids = set(queries["id"])
        new_top_ranked: dict[str, list[str]] = {}
        for query_id, doc_ids in top_ranked.items():
            query_id = query_replacements.get(query_id, query_id)  # noqa: PLW2901
            if query_id not in remaining_query_ids:
                continue
            ranked = new_top_ranked.setdefault(query_id, [])
            for doc_id in doc_ids:
                doc_id = doc_replacements.get(doc_id, doc_id)  # noqa: PLW2901
                if doc_id in kept_doc_ids and doc_id not in ranked:
                    ranked.append(doc_id)
        top_ranked = new_top_ranked

    n_removed = len(old_corpus) + len(old_queries) - len(corpus) - len(queries)
    return {
        "corpus": corpus,
        "queries": queries,
        "relevant_docs": filtered_relevant_docs,
        "top_ranked": top_ranked,
    }, n_removed
