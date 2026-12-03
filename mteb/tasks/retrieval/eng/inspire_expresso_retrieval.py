from __future__ import annotations

from hashlib import sha256
from heapq import nlargest
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Audio, Dataset, load_dataset
from huggingface_hub import hf_hub_download

from mteb._evaluators import RetrievalEvaluator
from mteb._evaluators.retrieval_metrics import make_score_dict
from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.models import EncoderProtocol, SearchEncoderWrapper, SearchProtocol

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Self

    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
    from mteb.models import MTEBModels
    from mteb.timing import TimingStack
    from mteb.types import EncodeKwargs, RetrievalOutputType, ScoresDict


def _model_inputs(rows: pa.Table) -> tuple[Dataset, list[str]]:
    """Remove source filenames and order recordings by a content-derived ID."""
    audio = pc.struct_field(rows["audio"], "bytes")
    texts = (
        rows["instruction"].to_pylist() if "instruction" in rows.column_names else None
    )
    ids = []
    for index, recording in enumerate(audio):
        digest = sha256(recording.as_buffer())
        if texts is None:
            ids.append("d" + digest.hexdigest())
        else:
            digest.update(b"\0" + texts[index].encode("utf-8"))
            ids.append("q" + digest.hexdigest())
    if len(ids) != len(set(ids)):
        raise ValueError(
            "Expected unique Expresso documents and audio-instruction pairs."
        )

    inputs = pa.table({"id": ids, "audio": audio})
    if texts is not None:
        inputs = inputs.append_column("text", rows["instruction"])
    # Sort the Arrow table itself so the backing rows also have the public order.
    dataset = Dataset(inputs.sort_by("id")).cast_column("audio", Audio())
    return dataset, ids


def _filter_full_corpus_results(
    results: RetrievalOutputType, data_split: RetrievalSplitData, top_k: int
) -> RetrievalOutputType:
    """Apply Expresso's candidate lists only after validating exhaustive results."""
    candidates = data_split["top_ranked"]
    if candidates is None:
        raise ValueError("Expresso requires its official per-query candidate lists.")
    if results.keys() != set(data_split["queries"]["id"]):
        raise ValueError("Full-corpus search must return scores for every query.")

    corpus_ids = set(data_split["corpus"]["id"])
    filtered = {}
    for qid, scores in results.items():
        if scores.keys() != corpus_ids or not all(map(isfinite, scores.values())):
            raise ValueError(
                f"Full-corpus search must return a finite score for every corpus document for query {qid!r}."
            )
        # Match trec_eval's descending document-ID tie break.
        kept = nlargest(top_k, candidates[qid], key=lambda doc: (scores[doc], doc))
        filtered[qid] = {doc: scores[doc] for doc in kept}
    return filtered


class INSPIREExpressoAT2ARetrieval(AbsTaskRetrieval):
    """Score all documents, filter by the released exclusions, then apply MTEB metrics.

    Equal scores follow trec_eval's document-ID tie break. The upstream script
    uses a seeded random tie break when ranking from embeddings.
    """

    metadata = TaskMetadata(
        name="INSPIREExpressoAT2ARetrieval",
        description=(
            "Retrieve human-recorded Expresso speech by following an instruction about "
            "the reference speaker, speaking style, or both. Each of 200 recordings "
            "has four instructions and each query has two relevant documents. The "
            "released exclusion lists reveal relevance when compared across queries, "
            "so the evaluator applies them after full-corpus scoring. Content hashes "
            "determine IDs and row order. The loader removes source filenames. "
            "Meta published the recordings in 2023 under CC BY-NC 4.0. The dates "
            "estimate when INSPIRE created its instructions. INSPIRE specifies no "
            "separate license for the instructions, relevance judgments, or exclusions."
        ),
        reference="https://www.isca-archive.org/interspeech_2026/li26r_interspeech.html",
        dataset={
            "path": "lca0503/INSPIRE",
            "revision": "4202b965891ca79897ce8cb639e08c591e993c06",
        },
        type="Any2AnyRetrieval",
        category="at2a",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="recall_at_10",
        # Bounds for the instructions: GPT-5.2's public release to the pinned data.
        date=("2025-12-11", "2026-02-04"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Speech Retrieval"],
        annotations_creators="derived",
        sample_creation="created",
        dialect=[],
        license="not specified",
        prompt={
            "query": "Follow the instruction to retrieve speech matching the reference recording."
        },
        bibtex_citation=r"""
@inproceedings{li26r_interspeech,
  author = {Li, Chen-An and Lee, Hung-yi},
  booktitle = {Interspeech 2026},
  doi = {10.21437/Interspeech.2026-1026},
  pages = {7324--7333},
  title = {INSPIRE: A Benchmark for Instruction-Aware Speech Retrieval},
  url = {https://www.isca-archive.org/interspeech_2026/li26r_interspeech.html},
  year = {2026},
}
""",
    )
    k_values = (1, 5, 10, 20, 50, 100)
    # The stock cross-encoder wrapper requires a shortlist.
    _support_cross_encoder = False

    @classmethod
    def load_expresso_split(
        cls, kind: Literal["query", "document"], columns: list[str]
    ) -> pa.Table:
        source = cls.metadata.dataset
        # Resolve just the pinned Expresso file, including from an offline Hub cache.
        path = hf_hub_download(
            repo_id=source["path"],
            revision=source["revision"],
            repo_type="dataset",
            filename=f"{kind}/Expresso-00000-of-00001.parquet",
        )
        data = load_dataset("parquet", data_files={"Expresso": path}, split="Expresso")
        return data.with_format("arrow", columns=columns)[:]

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return

        documents = self.load_expresso_split("document", ["audio_id", "audio"])
        corpus, ids = _model_inputs(documents)
        source_to_id = dict(zip(documents["audio_id"].to_pylist(), ids, strict=True))
        del documents
        rows = self.load_expresso_split(
            "query", ["audio", "instruction", "positive_documents", "excluded_ids"]
        )
        queries, query_ids = _model_inputs(rows)
        document_ids = list(corpus["id"])
        relevant_docs = {}
        candidates = {}
        judgments = rows.select(["positive_documents", "excluded_ids"]).to_pylist()
        for qid, row in zip(query_ids, judgments, strict=True):
            relevant_docs[qid] = {
                source_to_id[doc]: 1 for doc in row["positive_documents"]
            }
            excluded = {source_to_id[doc] for doc in row["excluded_ids"]}
            candidates[qid] = [doc for doc in document_ids if doc not in excluded]

        self.dataset = {
            "default": {
                "test": {
                    "corpus": corpus,
                    "queries": queries,
                    "relevant_docs": relevant_docs,
                    "top_ranked": candidates,
                }
            }
        }
        self.data_loaded = True

    def _evaluate_subset(
        self,
        model: MTEBModels,
        data_split: RetrievalSplitData,
        *,
        encode_kwargs: EncodeKwargs,
        hf_split: str,
        hf_subset: str,
        prediction_folder: Path | None = None,
        num_proc: int | None = None,
        timer: TimingStack,
        **kwargs: Any,
    ) -> ScoresDict:
        search_model: SearchProtocol
        if isinstance(model, SearchProtocol):
            search_model = model
        elif isinstance(model, EncoderProtocol):
            search_model = SearchEncoderWrapper(model)
        else:
            raise TypeError(
                "Expresso requires an encoder or a full-corpus search model."
            )

        retriever = RetrievalEvaluator(
            corpus=data_split["corpus"],
            queries=data_split["queries"],
            task_metadata=self.metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            top_k=len(data_split["corpus"]),
            top_ranked=None,
            timer=timer,
            **kwargs,
        )
        results = retriever(
            search_model, encode_kwargs=encode_kwargs, num_proc=num_proc
        )
        results = _filter_full_corpus_results(
            results, data_split, self._top_k + int(self.ignore_identical_ids)
        )
        if prediction_folder:
            self._save_task_predictions(
                results,
                model,
                prediction_folder,
                hf_subset=hf_subset,
                hf_split=hf_split,
            )

        with timer("Scoring", split=hf_split, subset=hf_subset):
            _, ndcg, mean_ap, recall, precision, naucs, mrr, naucs_mrr, hit_rate = (
                retriever.evaluate(
                    data_split["relevant_docs"],
                    results,
                    self.k_values,
                    ignore_identical_ids=self.ignore_identical_ids,
                    skip_first_result=self.skip_first_result,
                )
            )
        return make_score_dict(
            ndcg=ndcg,
            _map=mean_ap,
            recall=recall,
            precision=precision,
            mrr=mrr,
            naucs=naucs,
            naucs_mrr=naucs_mrr,
            hit_rate=hit_rate,
            task_scores={},
        )

    def convert_to_reranking(  # noqa: PLR6301
        self, top_ranked_path: str | Path, top_k: int = 10
    ) -> Self:
        raise ValueError(
            "Expresso requires the full corpus and its official candidate lists."
        )
