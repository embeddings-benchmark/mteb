from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.hybrid_wrappers import HybridSearch
from mteb.models.model_implementations.bge_models import bge_training_data
from mteb.models.model_implementations.evidence_desk_bm25f import EvidenceDeskBM25F
from mteb.models.model_meta import ModelMeta
from mteb.models.search_wrappers import SearchEncoderWrapper

if TYPE_CHECKING:
    from mteb.types import CorpusDatasetType, QueryDatasetType, RetrievalOutputType


class _ReusableDenseSearch(SearchEncoderWrapper):
    """Keep the indexed corpus available for successive batches of queries."""

    def index(self, corpus: CorpusDatasetType, **kwargs: Any) -> None:
        if "title" in corpus.column_names and any(t is None for t in corpus["title"]):
            titles = [t or "" for t in corpus["title"]]
            corpus = corpus.remove_columns(["title"]).add_column("title", titles)
        super().index(corpus, **kwargs)

    def search(self, queries: QueryDatasetType, **kwargs: Any) -> RetrievalOutputType:
        corpus = self.task_corpus
        if corpus is not None and (not len(corpus) or not len(queries)):
            return {qid: {} for qid in queries["id"]}
        try:
            return super().search(queries, **kwargs)
        finally:
            # SearchEncoderWrapper.search releases this reference after each call.
            self.task_corpus = corpus


def evidence_desk_hybrid_loader(
    model_name: str, revision: str | None = None, *, device: str | None = None
) -> HybridSearch:
    from mteb.models import EncoderProtocol
    from mteb.models.get_model_meta import get_model

    dense = get_model(
        "BAAI/bge-small-en-v1.5",
        revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        device=device,
    )
    if not isinstance(dense, EncoderProtocol):
        raise TypeError("Expected the pinned BGE model to be an encoder")
    return HybridSearch(
        [EvidenceDeskBM25F(evidence_desk_hybrid), _ReusableDenseSearch(dense)],
        weights=[0.5, 0.5],
        sub_model_top_k=100,
        fusion_strategy="rrf",
        rrf_k=60,
    )


evidence_desk_hybrid = ModelMeta(
    loader=evidence_desk_hybrid_loader,
    name="LuigiFischer.me/EvidenceDesk-Hybrid",
    revision="bm25f-bge-rrf-v1",
    release_date=None,
    languages=["eng-Latn"],
    model_type=["hybrid"],
    n_parameters=None,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license=None,
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Sentence Transformers"],
    reference="https://github.com/Futoro-Ai/smartfaqs-evidence-desk",
    similarity_fn_name=None,
    use_instructions=True,
    training_datasets=bge_training_data | {"SciFact"},
    output_dtypes=None,
)
