from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.hybrid_wrappers import HybridSearch
from mteb.models.model_implementations.evidence_desk_bm25f import EvidenceDeskBM25F
from mteb.models.model_implementations.jev import CANDIDATE_DEPTH, JevReranker
from mteb.models.model_meta import ModelMeta
from mteb.models.search_wrappers import SearchCrossEncoderWrapper
from mteb.types import PromptType

if TYPE_CHECKING:
    from mteb.models import SearchProtocol
    from mteb.types import (
        CorpusDatasetType,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )


class EvidenceDeskSearch:
    """Evidence Desk BM25F + BGE retrieval followed by listwise JEV scoring."""

    mteb_model_meta: ModelMeta

    def __init__(self, reranker: JevReranker, *, device: str | None = None) -> None:
        self.mteb_model_meta = reranker.mteb_model_meta
        self._rerank = SearchCrossEncoderWrapper(reranker)
        self._hybrid: HybridSearch | None = None
        self._device = device
        self._corpus_ids: set[str] | None = None
        self._corpus: CorpusDatasetType | None = None
        self._document_prompt_type: PromptType | None = PromptType.document

    def index(
        self,
        corpus: CorpusDatasetType,
        *,
        document_prompt_type: PromptType | None = PromptType.document,
        **kwargs: Any,
    ) -> None:
        self._corpus_ids = None
        if "title" in corpus.column_names:
            if any(title is None for title in corpus["title"]):
                titles = [title or "" for title in corpus["title"]]
                corpus = corpus.remove_columns(["title"]).add_column("title", titles)
        else:
            corpus = corpus.add_column("title", [""] * len(corpus))
        if len(corpus):
            if self._hybrid is None:
                from mteb.models.get_model_meta import get_model

                self._hybrid = HybridSearch(
                    [
                        EvidenceDeskBM25F(self.mteb_model_meta),
                        get_model(
                            "BAAI/bge-small-en-v1.5",
                            revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
                            device=self._device,
                        ),
                    ],
                    fusion_strategy="rrf",
                    rrf_k=60,
                    weights=[0.5, 0.5],
                    sub_model_top_k=CANDIDATE_DEPTH,
                )
            self._hybrid.index(
                corpus, document_prompt_type=document_prompt_type, **kwargs
            )
        self._rerank.index(corpus, **kwargs)
        self._document_prompt_type = document_prompt_type
        self._corpus = corpus
        self._corpus_ids = set(corpus["id"])

    def _candidate_scores(
        self, queries: QueryDatasetType, depth: int, **kwargs: Any
    ) -> RetrievalOutputType:
        if self._hybrid is None or self._corpus is None:
            raise RuntimeError("Hybrid retriever was not indexed")
        # SearchEncoderWrapper releases its corpus after each search. Rebind the
        # dense corpus without rebuilding the BM25 index.
        self._hybrid.wrapped_models[1].index(
            self._corpus, document_prompt_type=self._document_prompt_type, **kwargs
        )
        return self._hybrid.search(queries, top_k=depth, **kwargs)

    def search(
        self,
        queries: QueryDatasetType,
        *,
        top_k: int,
        top_ranked: TopRankedDocumentsType | None = None,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        corpus_ids = self._corpus_ids
        if corpus_ids is None:
            raise ValueError("Index a corpus before searching")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not len(queries) or not corpus_ids:
            return {qid: {} for qid in queries["id"]}

        depth = min(len(corpus_ids), CANDIDATE_DEPTH)
        wide: RetrievalOutputType = {}
        if top_ranked is None:
            first = self._candidate_scores(queries, depth, **kwargs)
            head = {qid: list(docs) for qid, docs in first.items()}
            if top_k > depth and depth < len(corpus_ids):
                # A depth change can change RRF itself. Use a wider fusion only
                # for the unreranked tail, never as input to the paid shortlist.
                wide = self._candidate_scores(queries, top_k, **kwargs)
            tail = {qid: list(docs) for qid, docs in wide.items()}
        else:
            supplied = {
                qid: list(dict.fromkeys(doc for doc in docs if doc in corpus_ids))
                for qid, docs in top_ranked.items()
            }
            head = {qid: docs[:depth] for qid, docs in supplied.items()}
            tail = supplied

        ranked = self._rerank.search(queries, top_ranked=head, top_k=depth, **kwargs)
        results: RetrievalOutputType = {}
        for qid, scores in ranked.items():
            order = sorted(scores, key=scores.__getitem__, reverse=True)
            order.extend(doc for doc in tail.get(qid, []) if doc not in scores)
            results[qid] = {
                doc: float(len(order) - i) for i, doc in enumerate(order[:top_k])
            }
        return results


def evidence_desk_loader(
    model_name: str,
    revision: str | None = None,
    *,
    device: str | None = None,
    max_retries: int = 0,
    requests_per_second: int = 7,
) -> SearchProtocol:
    return EvidenceDeskSearch(
        JevReranker(
            evidence_desk,
            max_retries=max_retries,
            requests_per_second=requests_per_second,
        ),
        device=device,
    )


evidence_desk = ModelMeta(
    loader=evidence_desk_loader,
    name="LuigiFischer.me/EvidenceDesk",
    revision="jev113-bm25f-mteb-v1",
    release_date=None,
    languages=["eng-Latn"],
    model_type=["hybrid"],
    n_parameters=None,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license=None,
    open_weights=False,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "API"],
    reference="https://github.com/Futoro-Ai/smartfaqs-evidence-desk",
    similarity_fn_name=None,
    use_instructions=False,
    training_datasets={"SciFact"},
    output_dtypes=None,
)
