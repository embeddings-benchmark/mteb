from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Any

from mteb._ranking import rank_documents
from mteb.models.search_wrappers import SearchCrossEncoderWrapper, SearchEncoderWrapper
from mteb.models.sentence_transformer_wrapper import MultiVectorSearchEncoderWrapper
from mteb.types import PromptType

from .evaluator import Evaluator
from .retrieval_metrics import (
    calculate_retrieval_scores,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models import SearchProtocol
    from mteb.timing import TimingStack
    from mteb.types import (
        CorpusDatasetType,
        EncodeKwargs,
        QueryDatasetType,
        RelevantDocumentsType,
        RetrievalEvaluationResult,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )


logger = logging.getLogger(__name__)


class RetrievalEvaluator(Evaluator):
    def __init__(  # noqa: PLR0913
        self,
        corpus: CorpusDatasetType,
        queries: QueryDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        top_k: int,
        top_ranked: TopRankedDocumentsType | None = None,
        qid: str | None = None,
        timer: TimingStack,
        query_prompt_type: PromptType | None = PromptType.query,
        document_prompt_type: PromptType | None = PromptType.document,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.corpus = corpus
        self.queries = queries
        self.top_ranked = top_ranked

        self.task_metadata = task_metadata
        self.hf_split = hf_split
        self.hf_subset = hf_subset
        self.qid = qid
        self.top_k = top_k
        self.timer = timer
        self.query_prompt_type = query_prompt_type
        self.document_prompt_type = document_prompt_type

    def __call__(  # type: ignore[override]  # ty: ignore[incompatible-method-override]
        self,
        model: SearchProtocol,
        *,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
    ) -> RetrievalOutputType:
        logger.info("Running retrieval task - Indexing corpus...")
        start_time = time.monotonic()
        model.index(
            corpus=self.corpus,
            task_metadata=self.task_metadata,
            hf_split=self.hf_split,
            hf_subset=self.hf_subset,
            encode_kwargs=encode_kwargs,
            num_proc=num_proc,
            document_prompt_type=self.document_prompt_type,
        )
        end_time = time.monotonic()
        encodes_corpus_during_search = isinstance(
            model, (SearchCrossEncoderWrapper, MultiVectorSearchEncoderWrapper)
        ) or (isinstance(model, SearchEncoderWrapper) and model.index_backend is None)
        if not encodes_corpus_during_search:
            self.timer.add_phase(
                "Encoding corpus",
                start=start_time,
                end=end_time,
                split=self.hf_split,
                subset=self.hf_subset,
            )

        search_kwargs: dict[str, Any] = dict(
            queries=self.queries,
            top_k=self.top_k,
            task_metadata=self.task_metadata,
            hf_split=self.hf_split,
            hf_subset=self.hf_subset,
            encode_kwargs=encode_kwargs,
            top_ranked=self.top_ranked,
            num_proc=num_proc,
            query_prompt_type=self.query_prompt_type,
        )

        # These wrappers record finer-grained phases (queries, corpus, similarity) themselves
        if isinstance(model, (SearchEncoderWrapper, MultiVectorSearchEncoderWrapper)):
            logger.info("Running retrieval task - Searching queries...")
            return self._validate_results(
                model.search(**search_kwargs, timer=self.timer)
            )

        search_phase_name = (
            "Encoding queries and documents"
            if encodes_corpus_during_search
            else "Encoding queries"
        )

        with self.timer(
            search_phase_name,
            split=self.hf_split,
            subset=self.hf_subset,
            log_message="Running retrieval task - Searching queries...",
        ):
            results = model.search(**search_kwargs)
        return self._validate_results(results)

    def search_multi_prompt(
        self,
        model: SearchProtocol,
        query_task_metadatas: Sequence[TaskMetadata],
        *,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
    ) -> list[RetrievalOutputType]:
        """Run retrieval for multiple query prompt variants, encoding the corpus once when supported."""
        if not query_task_metadatas:
            raise ValueError("query_task_metadatas must be non-empty.")

        if isinstance(model, SearchEncoderWrapper):
            logger.info("Running multi-prompt retrieval - Indexing corpus once...")
            start_time = time.monotonic()
            model.index(
                corpus=self.corpus,
                task_metadata=self.task_metadata,
                hf_split=self.hf_split,
                hf_subset=self.hf_subset,
                encode_kwargs=encode_kwargs,
                num_proc=num_proc,
                document_prompt_type=self.document_prompt_type,
            )
            end_time = time.monotonic()
            if model.index_backend is not None:
                self.timer.add_phase(
                    "Encoding corpus",
                    start=start_time,
                    end=end_time,
                    split=self.hf_split,
                    subset=self.hf_subset,
                )
            raw_results = model.search_multi_prompt(
                queries=self.queries,
                task_metadata=self.task_metadata,
                query_task_metadatas=query_task_metadatas,
                hf_split=self.hf_split,
                hf_subset=self.hf_subset,
                top_k=self.top_k,
                encode_kwargs=encode_kwargs,
                top_ranked=self.top_ranked,
                num_proc=num_proc,
                timer=self.timer,
                query_prompt_type=self.query_prompt_type,
            )
            return [self._validate_results(res) for res in raw_results]

        # Fallback for cross-encoders or custom SearchProtocol models without multi-prompt corpus reuse.
        all_results: list[RetrievalOutputType] = []
        for query_metadata in query_task_metadatas:
            prompt_evaluator = RetrievalEvaluator(
                corpus=self.corpus,
                queries=self.queries,
                task_metadata=query_metadata,
                hf_split=self.hf_split,
                hf_subset=self.hf_subset,
                top_k=self.top_k,
                top_ranked=self.top_ranked,
                qid=self.qid,
                timer=self.timer,
                query_prompt_type=self.query_prompt_type,
                document_prompt_type=self.document_prompt_type,
            )
            all_results.append(
                prompt_evaluator(
                    model,
                    encode_kwargs=encode_kwargs,
                    num_proc=num_proc,
                )
            )
        return all_results

    def _validate_results(self, results: RetrievalOutputType) -> RetrievalOutputType:
        """Reject missing queries and NaN scores before saving or filtering predictions.

        Entries for query ids that were not searched are dropped, so that they are not scored.
        """
        query_ids = set(self.queries["id"])
        missing_query_ids = [qid for qid in self.queries["id"] if qid not in results]
        if missing_query_ids:
            raise ValueError(
                f"{len(missing_query_ids)} of {len(self.queries)} queries have no entry in "
                f"the search results (first: {missing_query_ids[:3]}). Return an empty "
                "dict for a query with no results."
            )
        extra_query_ids = [qid for qid in results if qid not in query_ids]
        if extra_query_ids:
            logger.warning(
                f"Dropping {len(extra_query_ids)} search results for query ids that were not "
                f"searched (first: {extra_query_ids[:3]})."
            )
            results = {qid: rels for qid, rels in results.items() if qid in query_ids}
        for qid, scores in results.items():
            if any(map(math.isnan, scores.values())):
                raise ValueError(f"NaN similarity score for query {qid!r}")
        return results

    def evaluate(  # noqa: PLR6301
        self,
        qrels: RelevantDocumentsType,
        results: dict[str, dict[str, float]],
        k_values: Sequence[int],
        ignore_identical_ids: bool = False,
        skip_first_result: bool = False,
    ) -> RetrievalEvaluationResult:
        if ignore_identical_ids:
            logger.debug(
                "For evaluation, ``ignore_identical_ids=True`` is set to True, the evaluator will ignore identical query and document ids."
            )
        else:
            logger.debug(
                "For evaluation, we DO NOT ignore identical query and document ids (default), please explicitly set ``ignore_identical_ids=True`` to ignore this."
            )
        if ignore_identical_ids or skip_first_result:
            max_k = max(k_values)
            # +1 so skip_first_result still leaves max_k results after dropping one
            n_keep = max_k + 1 if skip_first_result else max_k
            for qid, rels in results.items():
                if ignore_identical_ids and qid in rels:
                    rels = rels.copy()  # noqa: PLW2901
                    del rels[qid]
                ranked = rank_documents(rels.items(), n_keep)
                if skip_first_result:
                    ranked = ranked[1:]
                results[qid] = dict(ranked[:max_k])
        return calculate_retrieval_scores(results, qrels, list(k_values))
