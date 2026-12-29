from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from tqdm.auto import tqdm

from mteb._ranking import rank_documents
from mteb.models.model_meta import ModelMeta
from mteb.models.models_protocols import (
    CrossEncoderProtocol,
    EncoderProtocol,
    SearchProtocol,
)
from mteb.models.search_wrappers import (
    SearchCrossEncoderWrapper,
    SearchEncoderWrapper,
)
from mteb.types import PromptType

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models.models_protocols import MTEBModels
    from mteb.types import (
        CorpusDatasetType,
        EncodeKwargs,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )

logger = logging.getLogger(__name__)


class HybridSearch:
    """Hybrid search wrapper that combines multiple models using a specified fusion strategy."""

    def __init__(
        self,
        models: Sequence[MTEBModels],
        weights: Sequence[float] | None = None,
        sub_model_top_k: int | None = None,
        fusion_strategy: Literal["rrf", "dbsf", "rsf"]
        | Callable[
            [Sequence[Mapping[str, float]], Sequence[float]], Mapping[str, float]
        ] = "rrf",
        rrf_k: int = 60,
    ) -> None:
        """Initialize the HybridSearch wrapper.

        Args:
            models: Sequence of sub-models to combine. Must contain at least two models.
            weights: Optional Sequence of weights for each sub-model. If None, equal weights are assigned.
            sub_model_top_k: Optional top-k documents to retrieve from individual retriever sub-models.
            fusion_strategy: Fusion strategy to combine sub-model scores.
                Options: "rrf" (Reciprocal Rank Fusion), "dbsf" (Distribution-Based Score Fusion),
                "rsf" (Relative Score Fusion), or a custom Callable.
            rrf_k: The rank constant used for Reciprocal Rank Fusion (default: 60).
        """
        if len(models) < 2:
            raise ValueError("At least two models must be provided for hybrid search.")

        self.weights: Sequence[float] = (
            [1.0 / len(models)] * len(models) if weights is None else weights
        )
        if len(self.weights) != len(models):
            raise ValueError("Length of weights must match the number of models.")

        if sub_model_top_k is not None and sub_model_top_k <= 0:
            raise ValueError("sub_model_top_k must be greater than 0")
        self.sub_model_top_k = sub_model_top_k

        if not isinstance(rrf_k, int):
            raise TypeError("rrf_k must be an integer")
        if rrf_k < 0:
            raise ValueError("rrf_k must be greater than or equal to 0")
        self.rrf_k = rrf_k

        self.wrapped_models: list[SearchProtocol] = []
        names = []

        for model in models:
            wrapped: SearchProtocol
            if isinstance(model, EncoderProtocol) and not isinstance(
                model, SearchProtocol
            ):
                wrapped = SearchEncoderWrapper(model)
            elif isinstance(model, CrossEncoderProtocol):
                wrapped = SearchCrossEncoderWrapper(model)
            elif isinstance(model, SearchProtocol):
                wrapped = model
            else:
                raise TypeError(
                    f"Expected a SearchProtocol, EncoderProtocol, or CrossEncoderProtocol, got {type(model)}"
                )

            self.wrapped_models.append(wrapped)

            meta = wrapped.mteb_model_meta
            if meta and meta.name:
                names.append(meta.name.rsplit("/", 1)[-1])
            else:
                names.append("unknown")

        self.fusion_name: str
        self._fuse_fn: Callable[
            [Sequence[Mapping[str, float]], Sequence[float]], Mapping[str, float]
        ]

        if isinstance(fusion_strategy, str):
            self.fusion_name = fusion_strategy
            if fusion_strategy == "rrf":
                self._fuse_fn = lambda q_scores, w: fuse_rrf(
                    q_scores, w, rrf_k=self.rrf_k
                )
            elif fusion_strategy == "dbsf":
                self._fuse_fn = fuse_dbsf
            elif fusion_strategy == "rsf":
                self._fuse_fn = fuse_relative_score_fusion
            else:
                raise ValueError(f"Unknown fusion strategy: {fusion_strategy}")
        elif callable(fusion_strategy):
            self.fusion_name = getattr(fusion_strategy, "__name__", "custom")
            self._fuse_fn = fusion_strategy
        else:
            raise TypeError(
                "fusion_strategy must be one of 'rrf', 'dbsf', 'rsf', or a callable"
            )

        combined_name = f"mteb/baseline-hybrid-{self.fusion_name}-{'-'.join(names)}"
        # Settings that differ from the defaults get their own results folder, so a
        # cached score from another configuration is not reused.
        experiment_kwargs: dict[str, Any] = {}
        if list(self.weights) != [1.0 / len(models)] * len(models):
            experiment_kwargs["weights"] = list(self.weights)
        if sub_model_top_k is not None:
            experiment_kwargs["sub_model_top_k"] = sub_model_top_k
        if fusion_strategy == "rrf" and rrf_k != 60:
            experiment_kwargs["rrf_k"] = rrf_k
        sub_model_kwargs = [
            m.mteb_model_meta.experiment_kwargs if m.mteb_model_meta else None
            for m in self.wrapped_models
        ]
        if any(sub_model_kwargs):
            experiment_kwargs["sub_model_kwargs"] = sub_model_kwargs

        self.mteb_model_meta = ModelMeta.create_empty(
            overwrites={
                "name": combined_name,
                "model_type": ["hybrid"],
                "experiment_kwargs": experiment_kwargs or None,
            }
        )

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
        """Index the corpus dataset using all sub-models."""
        logger.info("Indexing corpus using sub-models...")
        for model in tqdm(self.wrapped_models, desc="Indexing sub-models"):
            model.index(
                corpus,
                task_metadata=task_metadata,
                hf_split=hf_split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                num_proc=num_proc,
                document_prompt_type=document_prompt_type,
                **kwargs,
            )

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
        query_prompt_type: PromptType | None = PromptType.query,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Search the queries using all sub-models and fuse the results.

        Equal fused scores are ordered by descending document ID before selecting top-k.
        """
        if self.sub_model_top_k is None:
            sub_top_k = max(top_k, 100)
        else:
            sub_top_k = max(top_k, self.sub_model_top_k)

        logger.info("Running all sub-models...")

        all_results = []
        for model in tqdm(self.wrapped_models, desc="Sub-models"):
            res = model.search(
                queries=queries,
                top_k=sub_top_k,
                task_metadata=task_metadata,
                hf_split=hf_split,
                hf_subset=hf_subset,
                encode_kwargs=encode_kwargs,
                top_ranked=top_ranked,
                num_proc=num_proc,
                query_prompt_type=query_prompt_type,
                **kwargs,
            )
            all_results.append(res)

        fused_results: RetrievalOutputType = {}
        for row in queries:
            qid = row["id"]

            query_scores_list = []
            for model_index, res in enumerate(all_results, start=1):
                if qid not in res:
                    raise ValueError(
                        f"Sub-model {model_index} returned no entry for query {qid!r}. "
                        "Return an empty dict for a query with no results."
                    )
                query_scores_list.append(res[qid])

            fused_query_scores = self.fuse(query_scores_list)

            fused_results[qid] = dict(rank_documents(fused_query_scores.items(), top_k))

        return fused_results

    def fuse(
        self, query_scores_list: Sequence[Mapping[str, float]]
    ) -> Mapping[str, float]:
        """Fuse the query scores from multiple sub-models."""
        return self._fuse_fn(query_scores_list, self.weights)


def fuse_dbsf(
    query_scores_list: Sequence[Mapping[str, float]], weights: Sequence[float]
) -> Mapping[str, float]:
    """Fuse the query scores using Distribution-Based Score Fusion. (https://arxiv.org/html/2410.20878v1)"""
    fused: dict[str, float] = {}
    for scores, weight in zip(query_scores_list, weights, strict=True):
        if not scores or weight == 0:
            continue

        doc_ids = list(scores.keys())
        raw_scores = np.array(list(scores.values()), dtype=float)

        mu = np.mean(raw_scores)
        sigma = np.std(raw_scores)

        if sigma < 1e-9:
            normalized = np.full_like(raw_scores, 0.5)
        else:
            lower_limit = mu - 3 * sigma
            upper_limit = mu + 3 * sigma
            denom = upper_limit - lower_limit
            # Not clipped to [0, 1]: the best documents are often more than 3 sigma above
            # the mean, and clipping would tie them.
            normalized = (raw_scores - lower_limit) / denom

        for doc_id, norm_score in zip(doc_ids, normalized, strict=True):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * float(norm_score)

    return fused


def fuse_rrf(
    query_scores_list: Sequence[Mapping[str, float]],
    weights: Sequence[float],
    rrf_k: int = 60,
) -> Mapping[str, float]:
    """Fuse the query scores using Reciprocal Rank Fusion.

    Equal scores are ranked by descending document ID, matching retrieval evaluation.
    """
    fused: dict[str, float] = {}
    for scores, weight in zip(query_scores_list, weights, strict=True):
        if weight == 0:
            continue
        for rank, (doc_id, _) in enumerate(rank_documents(scores.items()), start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * (1.0 / (rrf_k + rank))
    return fused


def fuse_relative_score_fusion(
    query_scores_list: Sequence[Mapping[str, float]], weights: Sequence[float]
) -> Mapping[str, float]:
    """Fuse the query scores using Relative Score MinMax normalisation."""
    fused: dict[str, float] = {}
    for scores, weight in zip(query_scores_list, weights, strict=True):
        if not scores or weight == 0:
            continue

        doc_ids = list(scores.keys())
        raw_scores = np.array(list(scores.values()), dtype=float)

        min_s = np.min(raw_scores)
        max_s = np.max(raw_scores)

        if max_s == min_s:
            normalized = np.full_like(raw_scores, 0.5)
        else:
            normalized = (raw_scores - min_s) / (max_s - min_s)

        for doc_id, norm_score in zip(doc_ids, normalized, strict=True):
            fused[doc_id] = fused.get(doc_id, 0.0) + weight * float(norm_score)

    return fused
