from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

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

    def __call__(  # type: ignore[override]
        self,
        search_model: SearchProtocol,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
    ) -> RetrievalOutputType:
        logger.info("Running retrieval task - Indexing corpus...")
        start_time = time.monotonic()
        search_model.index(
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
            search_model, (SearchCrossEncoderWrapper, MultiVectorSearchEncoderWrapper)
        ) or (
            isinstance(search_model, SearchEncoderWrapper)
            and search_model.index_backend is None
        )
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
        if isinstance(
            search_model, (SearchEncoderWrapper, MultiVectorSearchEncoderWrapper)
        ):
            logger.info("Running retrieval task - Searching queries...")
            return search_model.search(**search_kwargs, timer=self.timer)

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
            return search_model.search(**search_kwargs)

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
            # Remove `identical ids` and trim the extra search result to max(k_values).
            max_k = max(k_values)
            for qid, rels in results.items():
                rels.pop(qid, None)
                if len(rels) > max_k:
                    # Same tie-break as trec_eval: score, then document id, descending.
                    kept = sorted(
                        rels.items(), key=lambda x: (x[1], x[0]), reverse=True
                    )
                    results[qid] = dict(kept[:max_k])
        else:
            logger.debug(
                "For evaluation, we DO NOT ignore identical query and document ids (default), please explicitly set ``ignore_identical_ids=True`` to ignore this."
            )
        return calculate_retrieval_scores(
            results, qrels, list(k_values), skip_first_result
        )
