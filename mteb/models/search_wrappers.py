from __future__ import annotations

import heapq
import logging
import time
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from tqdm.auto import tqdm

from mteb._create_dataloaders import (
    _unique_text_rows,
    create_dataloader,
)
from mteb._fast_column import fast_column_to_list
from mteb._ranking import check_scores, rank_documents
from mteb.timing import TimingStack
from mteb.types import (
    PromptType,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from datasets import Dataset
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import (
        Array,
        BatchedInput,
        CorpusDatasetType,
        EncodeKwargs,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )

    from .models_protocols import CrossEncoderProtocol, EncoderProtocol
    from .search_encoder_index.search_backend_protocol import IndexEncoderSearchProtocol

logger = logging.getLogger(__name__)


def _select_loader_rows(
    loader: DataLoader[BatchedInput], indices: list[int]
) -> DataLoader[BatchedInput]:
    """Rebuild a dataloader over the given rows of its dataset, without copying them.

    Args:
        loader: Dataloader created by `create_dataloader`.
        indices: Rows to load, possibly repeated.

    Returns:
        A dataloader with the same settings over the selected rows.
    """
    from torch.utils.data import DataLoader

    return DataLoader(
        cast("Dataset", loader.dataset).select(indices),
        batch_size=loader.batch_size,
        collate_fn=loader.collate_fn,
        num_workers=loader.num_workers,
        shuffle=False,
    )


def _select_embedding_rows(embeddings: Array, indices: list[int]) -> Array:
    """Select rows while preserving sparse tensors and variable-length token lists."""
    import torch

    if isinstance(embeddings, list):
        return cast("Array", [embeddings[i] for i in indices])
    if isinstance(embeddings, torch.Tensor):
        # Sparse tensors do not support indexing with a list.
        rows = torch.tensor(indices, device=embeddings.device)
        return embeddings.index_select(0, rows)
    return embeddings[indices]


def _top_k_documents(
    scores: torch.Tensor,
    doc_ids: list[str],
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return scores and column indices, breaking cutoff ties as in rank_documents.

    The merge can break ties among the documents it receives, but topk can
    discard a higher ID first. Look one score past the cutoff to
    detect exactly the rows where that can happen.
    """
    import torch

    check_scores(scores)
    width = min(top_k + 1, scores.shape[1])
    values, indices = scores.topk(width, dim=1)
    if top_k == 0 or top_k >= width:
        return values[:, :top_k], indices[:, :top_k]

    # Only the suffix equal to the first excluded score needs replacing.
    cutoff = values[:, top_k]
    values = values[:, :top_k]
    indices = indices[:, :top_k]
    counts = (values == cutoff[:, None]).sum(dim=1).tolist()
    if any(counts):
        # Equal scores give the ID tie-break order once for the whole chunk.
        columns = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        ordered = rank_documents((doc_id, 0.0) for doc_id in doc_ids)
        order = torch.tensor(
            [columns[doc_id] for doc_id, _ in ordered], device=scores.device
        )
        for row, count in enumerate(counts):
            if count:
                tied = scores[row].index_select(0, order) == cutoff[row]
                chosen = order[tied][:count]
                indices[row, -count:] = chosen
                values[row, -count:] = scores[row, chosen]

    return values, indices


def _merge_top_k(
    values: torch.Tensor,
    rows: torch.Tensor,
    doc_ids: list[str],
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the best `top_k` of each query's candidates, breaking cutoff ties as in rank_documents.

    Args:
        values: Candidate scores, one row per query.
        rows: Row of each candidate in `doc_ids`, with the same shape as `values`.
        doc_ids: IDs of the documents searched so far.
        top_k: Number of candidates to keep per query.

    Returns:
        The scores and rows of the candidates that are kept.
    """
    if values.shape[1] <= top_k:
        return values, rows

    best, columns = values.topk(top_k + 1, dim=1)
    tied_queries = (best[:, top_k - 1] == best[:, top_k]).nonzero().flatten().tolist()
    best = best[:, :top_k]
    best_rows = rows.gather(1, columns[:, :top_k])
    # topk picks arbitrarily among equal scores, so only these queries need their IDs compared
    for query in tied_queries:
        tied = rows[query][values[query] == best[query, -1]].tolist()
        tied.sort(key=doc_ids.__getitem__, reverse=True)
        slots = best[query] == best[query, -1]
        best_rows[query, slots] = best_rows.new_tensor(tied[: int(slots.sum())])
    return best, best_rows


def chunked_full_corpus_search(  # noqa: PLR0913, PLR0914
    *,
    task_corpus: CorpusDatasetType,
    corpus_chunk_size: int,
    query_idx_to_id: dict[int, str],
    query_embeddings: Array,
    task_metadata: TaskMetadata,
    hf_subset: str,
    hf_split: str,
    top_k: int,
    encode_kwargs: EncodeKwargs,
    encode_fn: Callable[..., Array],
    similarity_fn: Callable[[Array, Array], Array],
    num_proc: int | None = None,
    timer: TimingStack | None = None,
    document_prompt_type: PromptType | None = PromptType.document,
) -> dict[str, list[tuple[float, str]]]:
    """Chunk over `task_corpus`, encode + score each chunk against `query_embeddings`, and merge per-query top-k results.

    Shared by `SearchEncoderWrapper` (for any `EncoderProtocol` model, via
    `encode_fn=model.encode`/`similarity_fn=model.similarity`) and
    `MultiVectorSearchEncoderWrapper` ([mteb.models.sentence_transformer_wrapper][], via
    `encode_fn=self._encode`/`similarity_fn=self.model.similarity`, since `MultiVectorWrapper`
    deliberately has no public `encode()` -- see its docstring). Kept as a plain function taking
    `encode_fn`/`similarity_fn` callables, rather than a shared base class, since the two callers
    can't share one via inheritance: `SearchEncoderWrapper` wraps an *external* `EncoderProtocol`
    object (`self.model.encode(...)`), while `MultiVectorSearchEncoderWrapper` is a self-referential mixin
    (`self._encode(...)`) -- inheriting one from the other would collide on the meaning of
    `self.model` and reintroduce the very `encode()` exposure `MultiVectorWrapper` is built to
    avoid.

    Args:
        task_corpus: The (already-indexed) corpus to search.
        corpus_chunk_size: Number of documents to encode and score at once.
        query_idx_to_id: Maps each query's position in `query_embeddings` to its query ID.
        query_embeddings: Pre-encoded query embeddings.
        task_metadata: Metadata of the task, forwarded to `encode_fn`.
        hf_subset: Subset of the current task, forwarded to `encode_fn`.
        hf_split: Split of the current task, forwarded to `encode_fn`.
        top_k: Number of top documents to keep per query.
        encode_kwargs: Additional arguments to pass to `encode_fn`.
        encode_fn: Encodes a document dataloader into embeddings, matching `EncoderProtocol.encode`.
        similarity_fn: Scores query embeddings against document embeddings, matching
            `EncoderProtocol.similarity`.
        num_proc: Number of processes to use for dataloading.
        timer: Records a single "Searching corpus" phase; the per-chunk split between encoding
            and computing similarity is logged.
        document_prompt_type: Prompt type passed to `encode_fn` for the documents (the dataloader always uses
            `PromptType.document`).

    Returns:
        A dictionary mapping query IDs to a list of `(score, corpus_id)` tuples.
    """
    import torch

    timer = timer or TimingStack()
    results: dict[str, list[tuple[float, str]]] = {
        qid: [] for qid in query_idx_to_id.values()
    }
    corpus_ids: list[str] = []
    candidate_values: list[torch.Tensor] = []
    candidate_rows: list[torch.Tensor] = []
    itr = range(0, len(task_corpus), corpus_chunk_size)
    # Encoding and similarity alternate per chunk, so the timer gets a single phase for the
    # whole search (one row per chunk would bloat the saved results); the per-chunk split
    # is only logged.
    encoding_time = 0.0
    similarity_time = 0.0
    with timer("Searching corpus", split=hf_split, subset=hf_subset):
        for batch_num, corpus_start_idx in enumerate(
            tqdm(
                itr,
                desc="Searching corpus chunks",
                disable=not encode_kwargs.get("show_progress_bar", True),
            )
        ):
            logger.info(f"Encoding corpus chunk {batch_num + 1}/{len(itr)}...")
            corpus_end_idx = min(corpus_start_idx + corpus_chunk_size, len(task_corpus))
            sub_corpus = task_corpus.select(range(corpus_start_idx, corpus_end_idx))
            sub_corpus_ids = list(sub_corpus["id"])

            chunk_start = time.monotonic()
            sub_corpus_embeddings = encode_fn(
                create_dataloader(
                    sub_corpus,
                    task_metadata=task_metadata,
                    prompt_type=PromptType.document,
                    batch_size=encode_kwargs.get("batch_size", 32),
                    num_proc=num_proc,
                ),
                task_metadata=task_metadata,
                hf_split=hf_split,
                hf_subset=hf_subset,
                prompt_type=document_prompt_type,
                **encode_kwargs,
            )
            chunk_encoded = time.monotonic()

            scores = torch.as_tensor(
                similarity_fn(query_embeddings, sub_corpus_embeddings)
            )
            values, indices = _top_k_documents(scores, sub_corpus_ids, top_k)
            # Release this chunk before the next one is encoded; otherwise both chunks' embeddings
            # (possibly on the GPU, e.g. multi-vector models) are alive during the next encode.
            del sub_corpus_embeddings, scores

            corpus_ids.extend(sub_corpus_ids)
            candidate_values.append(values)
            candidate_rows.append(indices + corpus_start_idx)
            # Batch small chunks so we don't merge after every few documents.
            n_candidates = sum(chunk.shape[1] for chunk in candidate_values)
            last_chunk = corpus_end_idx == len(task_corpus)
            if n_candidates >= 2 * top_k or last_chunk:
                merged_values, merged_rows = _merge_top_k(
                    torch.cat(candidate_values, dim=1),
                    torch.cat(candidate_rows, dim=1),
                    corpus_ids,
                    top_k,
                )
                candidate_values, candidate_rows = [merged_values], [merged_rows]
            chunk_done = time.monotonic()

            encoding_time += chunk_encoded - chunk_start
            similarity_time += chunk_done - chunk_encoded
            logger.info(
                f"Corpus chunk {batch_num + 1}/{len(itr)}: encoding took "
                f"{chunk_encoded - chunk_start:.1f}s, computing similarity took "
                f"{chunk_done - chunk_encoded:.1f}s"
            )

        if candidate_values:
            best_values, best_rows = candidate_values[0].cpu(), candidate_rows[0].cpu()
            for q_idx, qid in query_idx_to_id.items():
                results[qid] = sorted(
                    zip(
                        best_values[q_idx].tolist(),
                        [corpus_ids[row] for row in best_rows[q_idx].tolist()],
                        strict=True,
                    ),
                    reverse=True,
                )
    logger.info(
        f"Searched {len(itr)} corpus chunk(s): encoding took {encoding_time:.1f}s, "
        f"computing similarity took {similarity_time:.1f}s"
    )
    return results


def rerank_top_ranked_documents(  # noqa: PLR0913
    *,
    task_corpus: CorpusDatasetType,
    query_idx_to_id: dict[int, str],
    query_embeddings: Array,
    top_ranked: TopRankedDocumentsType,
    top_k: int,
    task_metadata: TaskMetadata,
    hf_subset: str,
    hf_split: str,
    encode_kwargs: EncodeKwargs,
    encode_fn: Callable[..., Array],
    similarity_fn: Callable[[Array, Array], Array],
    num_proc: int | None = None,
    timer: TimingStack | None = None,
    document_prompt_type: PromptType | None = PromptType.document,
) -> dict[str, list[tuple[float, str]]]:
    """Encode the full corpus once, then rerank each query's pre-ranked `top_ranked` candidates against it.

    Shared by `SearchEncoderWrapper` and `MultiVectorSearchEncoderWrapper` -- see
    `chunked_full_corpus_search` for why this is a plain function rather than a shared base class.

    Args:
        task_corpus: The (already-indexed) corpus the `top_ranked` document IDs are drawn from.
        query_idx_to_id: Maps each query's position in `query_embeddings` to its query ID.
        query_embeddings: Pre-encoded query embeddings.
        top_ranked: Maps each query ID to its pre-ranked candidate document IDs.
        top_k: Number of top documents to keep per query.
        task_metadata: Metadata of the task, forwarded to `encode_fn`.
        hf_subset: Subset of the current task, forwarded to `encode_fn`.
        hf_split: Split of the current task, forwarded to `encode_fn`.
        encode_kwargs: Additional arguments to pass to `encode_fn`.
        encode_fn: Encodes a document dataloader into embeddings, matching `EncoderProtocol.encode`.
        similarity_fn: Scores query embeddings against document embeddings, matching
            `EncoderProtocol.similarity`.
        num_proc: Number of processes to use for dataloading.
        timer: Records "Encoding corpus" and "Computing similarity" phases.
        document_prompt_type: Prompt type passed to `encode_fn` for the documents (the dataloader always uses
            `PromptType.document`).

    Returns:
        A dictionary mapping query IDs to a list of `(score, corpus_id)` tuples.
    """
    import torch

    timer = timer or TimingStack()
    results: dict[str, list[tuple[float, str]]] = {
        qid: [] for qid in query_idx_to_id.values()
    }
    doc_id_to_idx = {doc: idx for idx, doc in enumerate(task_corpus["id"])}

    with timer("Encoding corpus", split=hf_split, subset=hf_subset):
        all_doc_embeddings = encode_fn(
            create_dataloader(
                task_corpus,
                task_metadata=task_metadata,
                prompt_type=PromptType.document,
                batch_size=encode_kwargs.get("batch_size", 32),
                num_proc=num_proc,
            ),
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=document_prompt_type,
            **encode_kwargs,
        )

    if isinstance(all_doc_embeddings, np.ndarray):
        all_doc_embeddings = torch.as_tensor(all_doc_embeddings)

    with timer("Computing similarity", split=hf_split, subset=hf_subset):
        for q_idx, qid in tqdm(
            query_idx_to_id.items(),
            desc="Reranking queries",
            disable=not encode_kwargs.get("show_progress_bar", True),
        ):
            if qid not in top_ranked:
                logger.warning(f"No pre-ranked documents found for query {qid}")
                continue
            ranked_ids = top_ranked[qid]
            if not ranked_ids:
                continue

            doc_indices = [doc_id_to_idx[doc_id] for doc_id in ranked_ids]
            candidate_embeddings = _select_embedding_rows(
                all_doc_embeddings, doc_indices
            )

            # Ensure the query embedding is scored as a batch of one.
            query_embedding = torch.as_tensor(query_embeddings[q_idx]).unsqueeze(0)

            scores = torch.as_tensor(
                similarity_fn(query_embedding, candidate_embeddings)
            )

            values, indices = _top_k_documents(scores, ranked_ids, top_k)
            results[qid] = [
                (score, ranked_ids[idx])
                for score, idx in zip(
                    values[0].tolist(), indices[0].tolist(), strict=True
                )
            ]
    return results


class SearchEncoderWrapper:
    """Wrapper for Encoder models to be used in search tasks."""

    task_corpus: CorpusDatasetType | None

    def __init__(
        self,
        model: EncoderProtocol,
        corpus_chunk_size: int = 50_000,
        index_backend: IndexEncoderSearchProtocol | None = None,
    ) -> None:
        """Wrap an encoder for search.

        Args:
            model: Encoder used to embed queries and documents.
            corpus_chunk_size: Number of documents to encode and score at once in full corpus search.
            index_backend: Optional search index; when given, the corpus is encoded during `index`.
        """
        self.model = model
        self.task_corpus = None
        self.mteb_model_meta = model.mteb_model_meta
        self.corpus_chunk_size = corpus_chunk_size
        self.index_backend = index_backend
        self.document_prompt_type: PromptType | None = PromptType.document

    def index(
        self,
        corpus: CorpusDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
        document_prompt_type: PromptType | None = PromptType.document,
        **kwargs: Any,
    ) -> None:
        """Index the corpus for retrieval.

        Args:
            corpus: Corpus dataset to index.
            task_metadata: Metadata of the task, used to determine how to index the corpus.
            hf_split: Split of current task, allows to know some additional information about current split.
            hf_subset: Subset of current task. Similar to `hf_split` to get more information
            encode_kwargs: Additional arguments to pass to the encoder during indexing.
            num_proc: Number of processes to use for dataloading.
            document_prompt_type: Prompt type passed to the model when encoding the documents, here or during
                `search`.
            **kwargs: Additional arguments. Currently unused.
        """
        # Always retain corpus for potential reranking or fallback flows
        self.task_corpus = corpus
        self.document_prompt_type = document_prompt_type
        if self.index_backend is not None:
            all_doc_embeddings = self.model.encode(
                create_dataloader(
                    corpus,
                    task_metadata=task_metadata,
                    prompt_type=PromptType.document,
                    num_proc=num_proc,
                    **encode_kwargs,
                ),
                task_metadata=task_metadata,
                hf_split=hf_split,
                hf_subset=hf_subset,
                prompt_type=document_prompt_type,
                **encode_kwargs,
            )

            self.index_backend.add_documents(all_doc_embeddings, corpus["id"])

    def search(  # noqa: PLR0913
        self,
        queries: QueryDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        top_k: int,
        encode_kwargs: EncodeKwargs,
        top_ranked: TopRankedDocumentsType | None = None,
        num_proc: int | None = None,
        timer: TimingStack | None = None,
        query_prompt_type: PromptType | None = PromptType.query,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Search the corpus for the given queries.

        Args:
            queries: Queries to find
            task_metadata: Task metadata
            hf_split: split of the dataset
            hf_subset: subset of the dataset
            top_ranked: Top-ranked documents for each query, mapping query IDs to a list of document IDs.
                Passed only from Reranking tasks.
            top_k: Number of top documents to return for each query.
            encode_kwargs: Additional arguments to pass to the encoder during indexing.
            num_proc: Number of processes to use for dataloading.
            timer: Records the search phases: "Encoding queries", then "Searching corpus" for a
                full corpus search, or "Encoding corpus" and "Computing similarity" when reranking.
                With an `index_backend`, the corpus is already encoded in `index`, so only
                "Computing similarity" follows. A new stack is used when not given.
            query_prompt_type: Prompt type passed to the model when encoding the queries.
            **kwargs: Additional arguments. Currently unused.

        Returns:
            Dictionary with query IDs as keys with dict as values, where each value is a mapping of document IDs to their relevance scores.
        """
        import torch

        if self.task_corpus is None:
            raise ValueError("Corpus must be indexed before searching.")
        timer = timer or TimingStack()

        queries_dataloader = create_dataloader(
            queries,
            task_metadata=task_metadata,
            prompt_type=PromptType.query,
            num_proc=num_proc,
            **encode_kwargs,
        )
        # Encode each distinct query text once, after instructions have been appended to it
        query_positions = None
        if task_metadata.get_modalities(PromptType.query) == ["text"]:
            query_rows, positions = _unique_text_rows(
                cast("Dataset", queries_dataloader.dataset)
            )
            if len(query_rows) < len(positions):
                queries_dataloader = _select_loader_rows(queries_dataloader, query_rows)
                query_positions = positions

        with timer("Encoding queries", split=hf_split, subset=hf_subset):
            query_embeddings = self.model.encode(
                queries_dataloader,
                task_metadata=task_metadata,
                hf_split=hf_split,
                hf_subset=hf_subset,
                prompt_type=query_prompt_type,
                **encode_kwargs,
            )
        if query_positions is not None:
            query_embeddings = _select_embedding_rows(query_embeddings, query_positions)
        query_idx_to_id = dict(enumerate(queries["id"]))

        if top_ranked is not None:
            logger.info("Reranking pre-ranked documents...")
            if self.index_backend is None:
                result_heaps = self._rerank_documents(
                    query_idx_to_id=query_idx_to_id,
                    query_embeddings=query_embeddings,
                    top_ranked=top_ranked,
                    top_k=top_k,
                    task_metadata=task_metadata,
                    hf_subset=hf_subset,
                    hf_split=hf_split,
                    encode_kwargs=encode_kwargs,
                    timer=timer,
                    document_prompt_type=self.document_prompt_type,
                    num_proc=num_proc,
                )
            else:
                with timer("Computing similarity", split=hf_split, subset=hf_subset):
                    cos_scores_top_k_values, cos_scores_top_k_idx = (
                        self.index_backend.search(
                            query_embeddings,
                            top_k,
                            similarity_fn=self.model.similarity,
                            top_ranked=top_ranked,
                            query_idx_to_id=query_idx_to_id,
                        )
                    )
                result_heaps = {qid: [] for qid in query_idx_to_id.values()}
                for query_itr in range(len(query_embeddings)):
                    qid = query_idx_to_id[query_itr]
                    if qid not in top_ranked:
                        continue
                    result_heaps = self._rerank_sort_results(
                        result_heaps=result_heaps,
                        query_id=qid,
                        ranked_ids=top_ranked[qid],
                        scores_top_k_idx=torch.tensor(
                            [cos_scores_top_k_idx[query_itr]]
                        ),
                        scores_top_k_values=torch.tensor(
                            [cos_scores_top_k_values[query_itr]]
                        ),
                    )
                self.index_backend.clear()
        else:
            logger.info("Performing full corpus search...")
            if self.index_backend is None:
                result_heaps = self._full_corpus_search(
                    query_idx_to_id=query_idx_to_id,
                    query_embeddings=query_embeddings,
                    task_metadata=task_metadata,
                    hf_subset=hf_subset,
                    hf_split=hf_split,
                    top_k=top_k,
                    encode_kwargs=encode_kwargs,
                    num_proc=num_proc,
                    timer=timer,
                    document_prompt_type=self.document_prompt_type,
                )
            else:
                with timer("Computing similarity", split=hf_split, subset=hf_subset):
                    cos_scores_top_k_values, cos_scores_top_k_idx = (
                        self.index_backend.search(
                            query_embeddings,
                            top_k,
                            similarity_fn=self.model.similarity,
                            top_ranked=None,
                            query_idx_to_id=None,
                        )
                    )
                result_heaps = {qid: [] for qid in query_idx_to_id.values()}
                result_heaps = self._sort_full_corpus_results(
                    result_heaps=result_heaps,
                    query_idx_to_id=query_idx_to_id,
                    query_embeddings=query_embeddings,
                    cos_scores_top_k_idx=cos_scores_top_k_idx,
                    cos_scores_top_k_values=cos_scores_top_k_values,
                    sub_corpus_ids=fast_column_to_list(self.task_corpus, "id"),
                    top_k=top_k,
                )
                self.index_backend.clear()

        # Reset the task corpus dataloader to None to free up memory
        self.task_corpus = None

        results: RetrievalOutputType = {qid: {} for qid in query_idx_to_id.values()}
        for qid in result_heaps:
            for score, corpus_id in result_heaps[qid]:
                results[qid][corpus_id] = score

        return results

    def _full_corpus_search(  # noqa: PLR0913
        self,
        *,
        query_idx_to_id: dict[int, str],
        query_embeddings: Array,
        task_metadata: TaskMetadata,
        hf_subset: str,
        hf_split: str,
        top_k: int,
        encode_kwargs: EncodeKwargs,
        timer: TimingStack,
        num_proc: int | None = None,
        document_prompt_type: PromptType | None = PromptType.document,
    ) -> dict[str, list[tuple[float, str]]]:

        logger.info("Encoding Corpus in batches (this might take a while)...")
        if self.task_corpus is None:
            raise ValueError("Corpus must be indexed before searching.")

        return chunked_full_corpus_search(
            task_corpus=self.task_corpus,
            corpus_chunk_size=self.corpus_chunk_size,
            query_idx_to_id=query_idx_to_id,
            query_embeddings=query_embeddings,
            task_metadata=task_metadata,
            hf_subset=hf_subset,
            hf_split=hf_split,
            top_k=top_k,
            encode_kwargs=encode_kwargs,
            encode_fn=self.model.encode,
            similarity_fn=self.model.similarity,
            num_proc=num_proc,
            timer=timer,
            document_prompt_type=document_prompt_type,
        )

    def _sort_full_corpus_results(  # noqa: PLR6301
        self,
        *,
        result_heaps: dict[str, list[tuple[float, str]]],
        query_idx_to_id: dict[int, str],
        query_embeddings: Array,
        cos_scores_top_k_idx: list[list[int]],
        cos_scores_top_k_values: list[list[float]],
        sub_corpus_ids: list[str],
        top_k: int,
    ) -> dict[str, list[tuple[float, str]]]:
        """Sort the heaps into descending order lists.

        Returns:
            A dictionary mapping query IDs to a sorted list of tuples, each containing a relevance score and a document ID.
        """
        for query_itr in range(len(query_embeddings)):
            query_id = query_idx_to_id[query_itr]
            for sub_corpus_id, score in zip(
                cos_scores_top_k_idx[query_itr],
                cos_scores_top_k_values[query_itr],
                strict=True,
            ):
                corpus_id = sub_corpus_ids[sub_corpus_id]
                if len(result_heaps[query_id]) < top_k:
                    # push item on the heap
                    heapq.heappush(result_heaps[query_id], (score, corpus_id))
                else:
                    # If item is larger than the smallest in the heap, push it on the heap then pop the smallest element
                    heapq.heappushpop(result_heaps[query_id], (score, corpus_id))
        return result_heaps

    def _rerank_documents(  # noqa: PLR0913
        self,
        *,
        query_idx_to_id: dict[int, str],
        query_embeddings: Array,
        top_ranked: TopRankedDocumentsType,
        top_k: int,
        task_metadata: TaskMetadata,
        hf_subset: str,
        hf_split: str,
        encode_kwargs: EncodeKwargs,
        timer: TimingStack,
        document_prompt_type: PromptType | None = PromptType.document,
        num_proc: int | None = None,
    ) -> dict[str, list[tuple[float, str]]]:
        """Rerank documents based on pre-ranked documents.

        Returns:
            A dictionary mapping query IDs to a list of tuples, each containing a relevance score and a document ID.
        """
        if self.task_corpus is None:
            raise ValueError("Corpus must be indexed before searching.")

        return rerank_top_ranked_documents(
            task_corpus=self.task_corpus,
            query_idx_to_id=query_idx_to_id,
            query_embeddings=query_embeddings,
            top_ranked=top_ranked,
            top_k=top_k,
            task_metadata=task_metadata,
            hf_subset=hf_subset,
            hf_split=hf_split,
            encode_kwargs=encode_kwargs,
            encode_fn=self.model.encode,
            similarity_fn=self.model.similarity,
            timer=timer,
            document_prompt_type=document_prompt_type,
            num_proc=num_proc,
        )

    def _rerank_sort_results(  # noqa: PLR6301
        self,
        result_heaps: dict[str, list[tuple[float, str]]],
        query_id: str,
        ranked_ids: list[str],
        scores_top_k_idx: torch.Tensor,
        scores_top_k_values: torch.Tensor,
    ) -> dict[str, list[tuple[float, str]]]:
        """Sort the heap into descending order list.

        Returns:
            A sorted list of tuples, each containing a relevance score and a document ID.
        """
        for doc_idx, score in zip(
            scores_top_k_idx[0].tolist(),
            scores_top_k_values[0].tolist(),
            strict=True,
        ):
            corpus_id = ranked_ids[doc_idx]
            heapq.heappush(result_heaps[query_id], (score, corpus_id))
        return result_heaps

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        """Encode inputs using the model's encode."""
        return self.model.encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )

    def similarity(
        self,
        embeddings1: Array,
        embeddings2: Array,
    ) -> Array:
        """Compute the similarity between two collections of embeddings."""
        return self.model.similarity(embeddings1, embeddings2)

    def similarity_pairwise(
        self,
        embeddings1: Array,
        embeddings2: Array,
    ) -> Array:
        """Compute the pairwise similarity between two collections of embeddings."""
        return self.model.similarity_pairwise(embeddings1, embeddings2)


class SearchCrossEncoderWrapper:
    """Wrapper for CrossEncoder models to be used in search tasks."""

    task_corpus: CorpusDatasetType | None

    def __init__(self, model: CrossEncoderProtocol):
        self.model = model
        self.task_corpus = None
        self.mteb_model_meta = model.mteb_model_meta

    def index(
        self,
        corpus: CorpusDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Index the corpus for retrieval.

        Args:
            corpus: Corpus dataset to index.
            task_metadata: Metadata of the task, used to determine how to index the corpus.
            hf_split: Split of current task, allows to know some additional information about current split.
            hf_subset: Subset of current task. Similar to `hf_split` to get more information
            encode_kwargs: Additional arguments to pass to the encoder during indexing.
            num_proc: Number of processes to use.
            **kwargs: Additional arguments. Currently unused.
        """
        self.task_corpus = corpus

    def search(
        self,
        queries: QueryDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        top_k: int,
        encode_kwargs: EncodeKwargs,
        top_ranked: TopRankedDocumentsType | None = None,
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Search the corpus using the given queries.

        Args:
            queries: Queries to find
            task_metadata: Task metadata
            hf_split: split of the dataset
            hf_subset: subset of the dataset
            top_ranked: Top-ranked documents for each query, mapping query IDs to a list of document IDs.
                Passed only from Reranking tasks.
            top_k: Number of top documents to return for each query.
            encode_kwargs: Additional arguments to pass to the encoder during indexing.
            num_proc: Number of processes to use.
            **kwargs: Additional arguments. Currently unused.

        Returns:
            Dictionary with query IDs as keys with dict as values, where each value is a mapping of document IDs to their relevance scores.
        """
        if top_ranked is None:
            raise ValueError(
                "CrossEncoder search requires top_ranked documents for reranking."
            )
        if self.task_corpus is None:
            raise ValueError("Corpus must be indexed before searching.")

        doc_id_to_idx = {doc: idx for idx, doc in enumerate(self.task_corpus["id"])}

        query_indices: list[int] = []
        doc_indices: list[int] = []
        doc_pairs_ids: list[tuple[str, str]] = []
        for query_idx, query_id in enumerate(queries["id"]):
            if query_id not in top_ranked:
                msg = f"No pre-ranked documents found for query {query_id}"
                logger.warning(msg)
                continue

            for corpus_id in top_ranked[query_id]:
                doc_pairs_ids.append((query_id, corpus_id))
                query_indices.append(query_idx)
                doc_indices.append(doc_id_to_idx[corpus_id])

        # Prepare before repeating rows per pair: preparation copies repeated
        # rows, which overflows Arrow for video queries.
        queries_loader = _select_loader_rows(
            create_dataloader(
                queries,
                task_metadata=task_metadata,
                # PromptType.query, matching SearchEncoderWrapper: on mixed-modality
                # tasks the query rows carry the query modality, and a
                # document prompt type would prepare them with the corpus modality.
                prompt_type=PromptType.query,
                num_proc=num_proc,
                **encode_kwargs,
            ),
            query_indices,
        )
        corpus_loader = _select_loader_rows(
            create_dataloader(
                self.task_corpus,
                task_metadata=task_metadata,
                prompt_type=PromptType.document,
                num_proc=num_proc,
                **encode_kwargs,
            ),
            doc_indices,
        )
        predictions = self.model.predict(
            inputs1=queries_loader,
            inputs2=corpus_loader,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            **encode_kwargs,
        )

        check_scores(predictions)
        results: RetrievalOutputType = {qid: {} for qid in queries["id"]}
        for (query_id, corpus_id), score in zip(
            doc_pairs_ids, predictions, strict=True
        ):
            results[query_id][corpus_id] = float(score)

        for query_id, scores in results.items():
            if len(scores) > top_k:
                results[query_id] = dict(rank_documents(scores.items(), top_k))

        return results
