from typing import Any

from datasets import Features, Value, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_BIBTEX_CITATION = r"""
@inproceedings{wasserman_real-mm-rag_2025,
  address = {Vienna, Austria},
  author = {Wasserman, Navve and Pony, Roi and Naparstek, Oshri and Goldfarb, Adi Raz and Schwartz, Eli and Barzelay, Udi and Karlinsky, Leonid},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2025.acl-long.1528},
  editor = {Che, Wanxiang and Nabende, Joyce and Shutova, Ekaterina and Pilehvar, Mohammad Taher},
  isbn = {979-8-89176-251-0},
  month = jul,
  pages = {31660--31683},
  publisher = {Association for Computational Linguistics},
  title = {{REAL}-{MM}-{RAG}: A Real-World Multi-Modal Retrieval Benchmark},
  url = {https://aclanthology.org/2025.acl-long.1528/},
  year = {2025},
}
"""


# Query column of each rephrasing level: level 0 is the original query, levels 1-3
# are rewritten with less and less wording shared with the page.
_LEVEL_COLUMNS = {
    "level_0": "query",
    "level_1": "rephrase_level_1",
    "level_2": "rephrase_level_2",
    "level_3": "rephrase_level_3",
}
_LEVEL_LANGS = {level: ["eng-Latn"] for level in _LEVEL_COLUMNS}


def _load_data(
    path: str,
    revision: str,
    splits: list[str],
    num_proc: int | None,
    query_columns: dict[str, str] | None = None,
) -> dict[str, dict[str, RetrievalSplitData]]:
    """Load the BEIR data, one subset per entry of `query_columns` (subset -> column).

    All subsets share the same corpus and qrels and differ only in the query text.
    """
    if query_columns is None:
        query_columns = {"default": "rephrase_level_3"}
    dataset: dict[str, dict[str, RetrievalSplitData]] = {
        subset: {} for subset in query_columns
    }

    for split in splits:
        all_queries = load_dataset(
            path,
            "queries",
            split=split,
            revision=revision,
            num_proc=num_proc,
        ).cast_column("query-id", Value("string"))

        corpus = load_dataset(
            path,
            "corpus",
            split=split,
            revision=revision,
            num_proc=num_proc,
        )
        corpus = (
            corpus.cast_column("corpus-id", Value("string"))
            .rename_column("corpus-id", "id")
            .select_columns(["id", "image"])
        )

        qrels = load_dataset(
            path,
            "qrels",
            split=split,
            revision=revision,
            num_proc=num_proc,
        )
        qrels = qrels.select_columns(["query-id", "corpus-id", "score"]).cast(
            Features(
                {
                    "query-id": Value("string"),
                    "corpus-id": Value("string"),
                    "score": Value("int32"),
                }
            )
        )
        qrels = qrels.to_polars()
        relevant_docs = {
            query_id[0]: dict(zip(group["corpus-id"], group["score"], strict=True))
            for query_id, group in qrels.group_by("query-id", maintain_order=False)
        }

        for subset, column in query_columns.items():
            queries = (
                all_queries.rename_column("query-id", "id")
                .rename_column(column, "text")
                .select_columns(["id", "text"])
            )
            dataset[subset][split] = RetrievalSplitData(
                corpus=corpus,
                queries=queries,
                relevant_docs=relevant_docs,
                top_ranked=None,
            )

    return dataset


class RealMMRAGFinReportRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RealMMRAGFinReportRetrieval",
        description="REAL-MM-RAG FinReport retrieves relevant page images from 19 financial reports containing text and tables. Evaluation uses the benchmark's most strongly rephrased (level 3) queries.",
        reference="https://aclanthology.org/2025.acl-long.1528/",
        dataset={
            "path": "ibm-research/REAL-MM-RAG_FinReport_BEIR",
            "revision": "e66ef8cc883d823483db7b5b71065eb7c1dae12c",
        },
        type="DocumentUnderstanding",
        category="t2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_5",
        date=("2005-01-01", "2023-12-31"),
        domains=["Non-fiction"],
        task_subtypes=["Image Text Retrieval"],
        license="https://cdla.dev/permissive-2-0/",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=_BIBTEX_CITATION,
        superseded_by="RealMMRAGFinReportRetrieval.v2",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_data(
            path=self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            splits=self.metadata.eval_splits,
            num_proc=num_proc,
        )
        self.data_loaded = True


class RealMMRAGFinSlidesRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RealMMRAGFinSlidesRetrieval",
        description="REAL-MM-RAG FinSlides retrieves relevant page images from 65 table-heavy quarterly financial presentations. Evaluation uses the benchmark's most strongly rephrased (level 3) queries.",
        reference="https://aclanthology.org/2025.acl-long.1528/",
        dataset={
            "path": "ibm-research/REAL-MM-RAG_FinSlides_BEIR",
            "revision": "41167605aed3ab0ff342ac8f318163c6e59b8b31",
        },
        type="DocumentUnderstanding",
        category="t2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_5",
        date=("2008-01-01", "2024-12-31"),
        domains=["Non-fiction"],
        task_subtypes=["Image Text Retrieval"],
        license="https://cdla.dev/permissive-2-0/",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=_BIBTEX_CITATION,
        superseded_by="RealMMRAGFinSlidesRetrieval.v2",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_data(
            path=self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            splits=self.metadata.eval_splits,
            num_proc=num_proc,
        )
        self.data_loaded = True


class RealMMRAGTechReportRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RealMMRAGTechReportRetrieval",
        description="REAL-MM-RAG TechReport retrieves relevant page images from 17 text-heavy IBM FlashSystem documents containing visual elements and tables. Evaluation uses the benchmark's most strongly rephrased (level 3) queries.",
        reference="https://aclanthology.org/2025.acl-long.1528/",
        dataset={
            "path": "ibm-research/REAL-MM-RAG_TechReport_BEIR",
            "revision": "13642f1f8d39e032757f4d0ee73814452fc76d17",
        },
        type="DocumentUnderstanding",
        category="t2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_5",
        date=("2024-01-01", "2025-02-18"),
        domains=["Non-fiction"],
        task_subtypes=["Image Text Retrieval"],
        license="https://cdla.dev/permissive-2-0/",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=_BIBTEX_CITATION,
        superseded_by="RealMMRAGTechReportRetrieval.v2",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_data(
            path=self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            splits=self.metadata.eval_splits,
            num_proc=num_proc,
        )
        self.data_loaded = True


class RealMMRAGTechSlidesRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RealMMRAGTechSlidesRetrieval",
        description="REAL-MM-RAG TechSlides retrieves relevant page images from 62 technical presentations on business and IT automation. Evaluation uses the benchmark's most strongly rephrased (level 3) queries.",
        reference="https://aclanthology.org/2025.acl-long.1528/",
        dataset={
            "path": "ibm-research/REAL-MM-RAG_TechSlides_BEIR",
            "revision": "614ad5cac2edd86756045f04075d335a3825a692",
        },
        type="DocumentUnderstanding",
        category="t2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_5",
        date=("2024-01-01", "2025-02-18"),
        domains=["Non-fiction"],
        task_subtypes=["Image Text Retrieval"],
        license="https://cdla.dev/permissive-2-0/",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=_BIBTEX_CITATION,
        superseded_by="RealMMRAGTechSlidesRetrieval.v2",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_data(
            path=self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            splits=self.metadata.eval_splits,
            num_proc=num_proc,
        )
        self.data_loaded = True


class RealMMRAGFinReportRetrievalv2(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RealMMRAGFinReportRetrieval.v2",
        description="REAL-MM-RAG FinReport retrieves relevant page images from 19 financial reports containing text and tables. Each subset is one query rephrasing level: level_0 holds the original queries and level_1 to level_3 hold rephrased queries that share less and less wording with the page. Level 0 is the main setting.",
        reference="https://aclanthology.org/2025.acl-long.1528/",
        dataset={
            "path": "ibm-research/REAL-MM-RAG_FinReport_BEIR",
            "revision": "e66ef8cc883d823483db7b5b71065eb7c1dae12c",
        },
        type="DocumentUnderstanding",
        category="t2i",
        eval_splits=["test"],
        eval_langs=_LEVEL_LANGS,
        main_score="ndcg_at_5",
        date=("2005-01-01", "2023-12-31"),
        domains=["Non-fiction"],
        task_subtypes=["Image Text Retrieval"],
        license="https://cdla.dev/permissive-2-0/",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=_BIBTEX_CITATION,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_data(
            path=self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            splits=self.metadata.eval_splits,
            num_proc=num_proc,
            query_columns={level: _LEVEL_COLUMNS[level] for level in self.hf_subsets},
        )
        self.data_loaded = True


class RealMMRAGFinSlidesRetrievalv2(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RealMMRAGFinSlidesRetrieval.v2",
        description="REAL-MM-RAG FinSlides retrieves relevant page images from 65 table-heavy quarterly financial presentations. Each subset is one query rephrasing level: level_0 holds the original queries and level_1 to level_3 hold rephrased queries that share less and less wording with the page. Level 0 is the main setting.",
        reference="https://aclanthology.org/2025.acl-long.1528/",
        dataset={
            "path": "ibm-research/REAL-MM-RAG_FinSlides_BEIR",
            "revision": "41167605aed3ab0ff342ac8f318163c6e59b8b31",
        },
        type="DocumentUnderstanding",
        category="t2i",
        eval_splits=["test"],
        eval_langs=_LEVEL_LANGS,
        main_score="ndcg_at_5",
        date=("2008-01-01", "2024-12-31"),
        domains=["Non-fiction"],
        task_subtypes=["Image Text Retrieval"],
        license="https://cdla.dev/permissive-2-0/",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=_BIBTEX_CITATION,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_data(
            path=self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            splits=self.metadata.eval_splits,
            num_proc=num_proc,
            query_columns={level: _LEVEL_COLUMNS[level] for level in self.hf_subsets},
        )
        self.data_loaded = True


class RealMMRAGTechReportRetrievalv2(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RealMMRAGTechReportRetrieval.v2",
        description="REAL-MM-RAG TechReport retrieves relevant page images from 17 text-heavy IBM FlashSystem documents containing visual elements and tables. Each subset is one query rephrasing level: level_0 holds the original queries and level_1 to level_3 hold rephrased queries that share less and less wording with the page. Level 0 is the main setting.",
        reference="https://aclanthology.org/2025.acl-long.1528/",
        dataset={
            "path": "ibm-research/REAL-MM-RAG_TechReport_BEIR",
            "revision": "13642f1f8d39e032757f4d0ee73814452fc76d17",
        },
        type="DocumentUnderstanding",
        category="t2i",
        eval_splits=["test"],
        eval_langs=_LEVEL_LANGS,
        main_score="ndcg_at_5",
        date=("2024-01-01", "2025-02-18"),
        domains=["Non-fiction"],
        task_subtypes=["Image Text Retrieval"],
        license="https://cdla.dev/permissive-2-0/",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=_BIBTEX_CITATION,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_data(
            path=self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            splits=self.metadata.eval_splits,
            num_proc=num_proc,
            query_columns={level: _LEVEL_COLUMNS[level] for level in self.hf_subsets},
        )
        self.data_loaded = True


class RealMMRAGTechSlidesRetrievalv2(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RealMMRAGTechSlidesRetrieval.v2",
        description="REAL-MM-RAG TechSlides retrieves relevant page images from 62 technical presentations on business and IT automation. Each subset is one query rephrasing level: level_0 holds the original queries and level_1 to level_3 hold rephrased queries that share less and less wording with the page. Level 0 is the main setting.",
        reference="https://aclanthology.org/2025.acl-long.1528/",
        dataset={
            "path": "ibm-research/REAL-MM-RAG_TechSlides_BEIR",
            "revision": "614ad5cac2edd86756045f04075d335a3825a692",
        },
        type="DocumentUnderstanding",
        category="t2i",
        eval_splits=["test"],
        eval_langs=_LEVEL_LANGS,
        main_score="ndcg_at_5",
        date=("2024-01-01", "2025-02-18"),
        domains=["Non-fiction"],
        task_subtypes=["Image Text Retrieval"],
        license="https://cdla.dev/permissive-2-0/",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=_BIBTEX_CITATION,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_data(
            path=self.metadata.dataset["path"],
            revision=self.metadata.dataset["revision"],
            splits=self.metadata.eval_splits,
            num_proc=num_proc,
            query_columns={level: _LEVEL_COLUMNS[level] for level in self.hf_subsets},
        )
        self.data_loaded = True
