from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SadeemQuestionRetrieval(AbsTaskRetrieval):
    _EVAL_SPLIT = "test"

    metadata = TaskMetadata(
        name="SadeemQuestionRetrieval",
        dataset={
            "path": "mteb/SadeemQuestionRetrieval",
            "revision": "abe42d6129c3ab7d67df3c4a3325b8a57ab88f79",
        },
        reference="https://huggingface.co/datasets/sadeem-ai/sadeem-ar-eval-retrieval-questions",
        description="SadeemQuestion: A Benchmark Data Set for Community Question-Retrieval Research",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=[_EVAL_SPLIT],
        eval_langs=["ara-Arab"],
        main_score="ndcg_at_10",
        date=("2024-01-01", "2024-04-01"),
        domains=["Written", "Written"],
        task_subtypes=["Article retrieval"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        superseded_by="SadeemQuestionRetrieval.v2",
        bibtex_citation=None,
    )


class SadeemQuestionRetrievalV2(AbsTaskRetrieval):
    """Deduplicated version of `SadeemQuestionRetrieval`."""

    metadata = SadeemQuestionRetrieval.metadata.model_copy(
        update={
            "name": "SadeemQuestionRetrieval.v2",
            "description": (
                f"{SadeemQuestionRetrieval.metadata.description} "
                "Version 2 deduplicates the corpus (keeping the first "
                "occurrence of each text, reducing it from 22,979 to 18,174 "
                "unique documents) and remaps relevance judgments to the "
                "retained canonical document IDs; in version 1, every "
                "relevant passage appeared three times under different IDs "
                "with only one judged relevant."
            ),
            "domains": ["Written"],
            "adapted_from": ["SadeemQuestionRetrieval"],
            "superseded_by": None,
        }
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Deduplicate corpus passages and remap relevance judgments.

        Args:
            num_proc: Unused; accepted for `AbsTask.load_data` compatibility.
            **kwargs: Unused; accepted for forward compatibility.
        """
        for subset in self.dataset.values():
            for data in subset.values():
                corpus = data["corpus"]
                keep_indices: list[int] = []
                canonical_id_by_text: dict[str, str] = {}
                doc_replacements: dict[str, str] = {}

                for i, (doc_id, text) in enumerate(
                    zip(corpus["id"], corpus["text"], strict=True)
                ):
                    key = text.strip()
                    canonical_id = canonical_id_by_text.get(key)
                    if canonical_id is None:
                        canonical_id_by_text[key] = doc_id
                        keep_indices.append(i)
                    else:
                        doc_replacements[doc_id] = canonical_id

                data["corpus"] = corpus.select(indices=keep_indices)
                remapped_qrels: dict[str, dict[str, int]] = {}
                for query_id, docs in data["relevant_docs"].items():
                    scores: dict[str, int] = {}
                    for doc_id, score in docs.items():
                        canonical_id = doc_replacements.get(doc_id, doc_id)
                        # Keep the highest score if duplicates of one passage
                        # were judged differently for the same query.
                        scores[canonical_id] = max(
                            scores.get(canonical_id, score), score
                        )
                    remapped_qrels[query_id] = scores
                data["relevant_docs"] = remapped_qrels
