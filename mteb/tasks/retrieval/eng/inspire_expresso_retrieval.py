from __future__ import annotations

from hashlib import sha256
from heapq import nlargest
from math import isfinite
from typing import TYPE_CHECKING, Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Audio, Dataset, load_dataset
from huggingface_hub import hf_hub_download

from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores
from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Self

    from mteb.types import RelevantDocumentsType, RetrievalOutputType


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
    results: RetrievalOutputType,
    corpus_ids: set[str],
    excluded_ids: dict[str, set[str]],
    top_k: int,
) -> RetrievalOutputType:
    """Apply the official exclusions after validating exhaustive search results."""
    if results.keys() != excluded_ids.keys():
        raise ValueError("Full-corpus search must return scores for every query.")

    filtered = {}
    for qid, scores in results.items():
        if scores.keys() != corpus_ids or not all(map(isfinite, scores.values())):
            raise ValueError(
                f"Full-corpus search must return a finite score for every corpus document for query {qid!r}."
            )
        # Match trec_eval's descending document-ID tie break.
        eligible = corpus_ids - excluded_ids[qid]
        kept = nlargest(top_k, eligible, key=lambda doc: (scores[doc], doc))
        filtered[qid] = {doc: scores[doc] for doc in kept}
    return filtered


class INSPIREExpressoAT2ARetrieval(AbsTaskRetrieval):
    """Apply the official exclusions to full-gallery scores for INSPIRE metrics.

    Equal scores follow trec_eval's document-ID tie break. The upstream script
    uses a seeded random tie break when ranking from embeddings.
    """

    metadata = TaskMetadata(
        name="INSPIREExpressoAT2ARetrieval",
        description=(
            "Retrieve human-recorded Expresso speech by following an instruction about "
            "the reference speaker, speaking style, or both. Each of 200 reference "
            "recordings has four instructions. For each query, the model ranks 3,861 "
            "recordings. After the official exclusions, 2,870 to 3,743 candidates "
            "remain, including two labeled positives. Recall@10 measures the fraction "
            "of those two found in the top ten. The exclusion lists reveal relevance "
            "across queries, so INSPIRE metrics apply them after scoring. Standard "
            "metrics and saved predictions use the full gallery. Content hashes "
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
        main_score="inspire_recall_at_10",
        # Bounds for the instructions: GPT-5.2's public release to the pinned data.
        date=("2025-12-11", "2026-02-04"),
        domains=["Spoken", "Speech"],
        task_subtypes=["Speech Retrieval"],
        annotations_creators="derived",
        sample_creation="created",
        dialect=[],
        # Meta's terms cover the recordings. INSPIRE gives no license for its annotations.
        license="https://github.com/facebookresearch/textlesslib/blob/main/examples/expresso/dataset/README.md#license",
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
        relevant_docs = {}
        excluded_ids = {}
        judgments = rows.select(["positive_documents", "excluded_ids"]).to_pylist()
        for qid, row in zip(query_ids, judgments, strict=True):
            relevant_docs[qid] = {
                source_to_id[doc]: 1 for doc in row["positive_documents"]
            }
            excluded_ids[qid] = {source_to_id[doc] for doc in row["excluded_ids"]}

        self._excluded_ids = excluded_ids
        # Request the full run for task-specific scoring while retaining the metric cutoffs.
        self._top_k = len(corpus)
        self.dataset = {
            "default": {
                "test": {
                    "corpus": corpus,
                    "queries": queries,
                    "relevant_docs": relevant_docs,
                    "top_ranked": None,
                }
            }
        }
        self.data_loaded = True

    def task_specific_scores(
        self,
        scores: dict[str, dict[str, float]],
        qrels: RelevantDocumentsType,
        results: RetrievalOutputType,
        hf_split: str,
        hf_subset: str,
    ) -> dict[str, float]:
        corpus_ids = set(self.dataset[hf_subset][hf_split]["corpus"]["id"])
        filtered = _filter_full_corpus_results(
            results, corpus_ids, self._excluded_ids, max(self.k_values)
        )
        metrics = calculate_retrieval_scores(filtered, qrels, self.k_values)
        return {
            **{
                f"inspire_recall_at_{k}": metrics.recall[f"Recall@{k}"]
                for k in self.k_values
            },
            "inspire_ndcg_at_10": metrics.ndcg["NDCG@10"],
        }

    def convert_to_reranking(  # noqa: PLR6301
        self, top_ranked_path: str | Path, top_k: int = 10
    ) -> Self:
        raise ValueError(
            "Expresso requires the full corpus and its official candidate lists."
        )
