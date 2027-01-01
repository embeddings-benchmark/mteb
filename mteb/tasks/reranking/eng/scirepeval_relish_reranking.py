from __future__ import annotations

from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.types import PromptType


class SciRepEvalRELISHReranking(AbsTaskRetrieval):
    document_prompt_type = PromptType.query

    metadata = TaskMetadata(
        name="SciRepEvalRELISHReranking",
        description=(
            "Biomedical scientific paper reranking from RELISH (RElevant LIterature SearcH) "
            "as packaged in SciRepEval. Given the title and abstract of a seed PubMed article, "
            "rank 53 to 60 expert-judged candidate PubMed articles by graded relevance "
            "(0 = irrelevant, 1 = partially relevant, 2 = relevant). Contains 3,190 query "
            "articles, 160,869 unique candidate articles, and 191,245 judged query-candidate pairs."
        ),
        reference="https://doi.org/10.1093/database/baz085",
        dataset={
            "path": "allenai/scirepeval",
            "name": "relish",
            "revision": "781d35d1bf87253b3dcd0fadcb82bfbee9c244f1",
            "split": "evaluation",
        },
        type="Reranking",
        category="t2t",
        modalities=["text"],
        eval_splits=["evaluation"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2017-01-01", "2018-07-27"),
        domains=["Academic", "Medical", "Written"],
        task_subtypes=["Scientific Reranking"],
        # Original RELISH relevance annotations are released under CC0
        # (https://doi.org/10.1093/database/baz085); the SciRepEval compilation
        # with PubMed/Semantic Scholar titles and abstracts is released under ODC-BY.
        license="odc-by",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        prompt="Given the title and abstract of a biomedical research article, retrieve relevant biomedical research articles",
        bibtex_citation=r"""
@article{brown_large_2019,
  author = {Brown, Peter and {RELISH Consortium} and Zhou, Yaoqi},
  doi = {10.1093/database/baz085},
  journal = {Database},
  month = jan,
  pages = {baz085},
  publisher = {Oxford University Press},
  title = {Large expert-curated database for benchmarking document similarity detection in biomedical literature search},
  url = {https://doi.org/10.1093/database/baz085},
  volume = {2019},
  year = {2019},
}

@inproceedings{singh_scirepeval_2023,
  address = {Singapore},
  author = {Singh, Amanpreet  and
D{'}Arcy, Mike  and
Cohan, Arman  and
Downey, Doug  and
Feldman, Sergey},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/v1/2023.emnlp-main.338},
  month = dec,
  pages = {5548--5566},
  publisher = {Association for Computational Linguistics},
  title = {{SciRepEval: A Multi-Format Benchmark for Scientific Document Representations}},
  url = {https://aclanthology.org/2023.emnlp-main.338/},
  year = {2023},
}
""",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        from datasets import Dataset, load_dataset

        raw = load_dataset(**self.metadata.dataset)
        query_ids: list[str] = []
        query_texts: list[str] = []
        corpus_by_id: dict[str, tuple[str, str]] = {}
        relevant_docs: dict[str, dict[str, int]] = {}
        top_ranked: dict[str, list[str]] = {}

        for row in raw:
            query = row["query"]
            qid = str(query["doc_id"])
            query_ids.append(qid)
            query_texts.append(
                f"{(query['title'] or '').strip()} {(query['abstract'] or '').strip()}".strip()
            )

            qrels_for_q: dict[str, int] = {}
            cands_for_q: list[str] = []
            for cand in row["candidates"]:
                cid = str(cand["doc_id"])
                if cid not in corpus_by_id:
                    corpus_by_id[cid] = (
                        (cand["title"] or "").strip(),
                        (cand["abstract"] or "").strip(),
                    )
                qrels_for_q[cid] = int(cand["score"])
                cands_for_q.append(cid)
            relevant_docs[qid] = qrels_for_q
            top_ranked[qid] = cands_for_q

        self.dataset = {
            "default": {
                "evaluation": RetrievalSplitData(
                    corpus=Dataset.from_dict(
                        {
                            "id": list(corpus_by_id.keys()),
                            "title": [title for title, _ in corpus_by_id.values()],
                            "text": [abstract for _, abstract in corpus_by_id.values()],
                        }
                    ),
                    queries=Dataset.from_dict({"id": query_ids, "text": query_texts}),
                    relevant_docs=relevant_docs,
                    top_ranked=top_ranked,
                )
            }
        }
        self.data_loaded = True
