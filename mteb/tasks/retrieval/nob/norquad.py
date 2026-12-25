from typing import Any

from datasets import Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata


class NorQuadRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="NorQuadRetrieval",
        dataset={
            "path": "mteb/NorQuadRetrieval",
            "revision": "3960e9daeab87d09d72c5547745e9909cdd75549",
        },
        description="Human-created question for Norwegian wikipedia passages.",
        reference="https://aclanthology.org/2023.nodalida-1.17/",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["nob-Latn"],
        main_score="ndcg_at_10",
        date=("2022-01-01", "2023-12-31"),
        task_subtypes=["Question answering"],
        domains=["Encyclopaedic", "Non-fiction", "Written"],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{ivanova_norquad_2023,
  address = {T{\'o}rshavn, Faroe Islands},
  archiveprefix = {arXiv},
  author = {Ivanova, Sardana  and
Andreassen, Fredrik  and
Jentoft, Matias  and
Wold, Sondre  and
{\O}vrelid, Lilja},
  booktitle = {Proceedings of the 24th Nordic Conference on Computational Linguistics (NoDaLiDa)},
  editor = {Alum{\"a}e, Tanel  and
Fishel, Mark},
  eprint = {2305.01957},
  month = may,
  pages = {159--168},
  publisher = {University of Tartu Library},
  title = {{N}or{Q}u{AD}: {N}orwegian Question Answering Dataset},
  url = {https://aclanthology.org/2023.nodalida-1.17},
  year = {2023},
}
""",
        prompt={
            "query": "Given a question in Norwegian, retrieve the answer from Wikipedia articles"
        },
        superseded_by="NorQuadRetrieval.v2",
    )


class NorQuadRetrievalV2(AbsTaskRetrieval):
    metadata = NorQuadRetrieval.metadata.model_copy(
        update={
            "name": "NorQuadRetrieval.v2",
            "dataset": {
                "path": "mteb/norquad_retrieval",
                "revision": "9dcfcdb2aa578dd178330d49bf564248935f7fbe",
            },
            "description": "Human-created questions for Norwegian Wikipedia and news passages. Version 2 has the same questions as version 1 with a corrected corpus: in version 1, passages and answers that also occur in the train or validation split are missing, and their relevance judgments point to ids that are not in the corpus or belong to another document. Answers of 3 characters or less are not used as documents.",
            "domains": ["Encyclopaedic", "News", "Non-fiction", "Written"],
            "adapted_from": ["NorQuadRetrieval"],
            "superseded_by": None,
        }
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Build the corpus of each split from its own passages and answers."""
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        for split in self.eval_splits:
            ds = load_dataset(**self.metadata.dataset, split=split)
            ds = ds.shuffle(seed=42).select(range(1024))  # the version 1 questions
            doc_ids: dict[str, str] = {}
            relevant_docs = {}
            for i, (context, answers) in enumerate(
                zip(ds["context"], ds["answers"], strict=True)
            ):
                relevant_docs[f"q{i}"] = {
                    doc_ids.setdefault(text, f"d{len(doc_ids)}"): 1
                    for text in (context, answers["text"][0])
                    if len(text) > 3
                }
            self.dataset["default"][split] = RetrievalSplitData(
                corpus=Dataset.from_dict(
                    {"id": list(doc_ids.values()), "text": list(doc_ids)}
                ),
                queries=Dataset.from_dict(
                    {"id": list(relevant_docs), "text": ds["question"]}
                ),
                relevant_docs=relevant_docs,
                top_ranked=None,
            )
        self.data_loaded = True
