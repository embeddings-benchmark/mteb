from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata


class SkillRetRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SkillRetRetrieval",
        description="SkillRet: retrieve the agent skills that a user request needs. The requests were written by Claude Opus 4.6 and reviewed by people; the skills are SKILL.md files from public GitHub repositories under the MIT or Apache-2.0 licence. The test split has 4,392 requests over 6,006 skills, each request needing one to three of them. Each document is `name | description | skill_md`, as in the benchmark's evaluation code.",
        reference="https://arxiv.org/abs/2605.05726",
        dataset={
            "path": "ThakiCloud/SKILLRET",
            "revision": "6583d7d2ed07644d0fb8938ed8178f3a7dc42a12",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2026-01-01", "2026-05-06"),
        domains=["Programming", "Written"],
        task_subtypes=[],
        license="apache-2.0",
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="LM-generated and verified",
        bibtex_citation=r"""
@misc{kang_skillret_2026,
  archiveprefix = {arXiv},
  author = {Ryangkyung Kang and Hongcheol Cho and Youngeun Kim},
  eprint = {2605.05726},
  primaryclass = {cs.AI},
  title = {SkillRet: A Large-Scale Benchmark for Skill Retrieval in LLM Agents},
  url = {https://arxiv.org/abs/2605.05726},
  year = {2026},
}
""",
        prompt={
            "query": "Given a skill search query, retrieve relevant skills that match the query"
        },
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        split = self.metadata.eval_splits[0]

        def load(config: str) -> Dataset:
            return load_dataset(
                self.metadata.dataset["path"],
                config,
                split=split,
                revision=self.metadata.dataset["revision"],
                num_proc=num_proc,
            )

        # Document text follows `build_skill_text` in the benchmark's evaluation code:
        # https://github.com/ThakiCloud/SKILLRET/blob/0cc508e6bfcfff1fe6352d90ff5957ba38a64bba/skillret/eval.py#L84-L89
        skills = load("skills")
        corpus = Dataset.from_dict(
            {
                "id": skills["id"],
                "text": [
                    f"{name.strip()} | {description.strip()} | {skill_md.strip()}"
                    for name, description, skill_md in zip(
                        skills["name"],
                        skills["description"],
                        skills["skill_md"],
                        strict=True,
                    )
                ],
            }
        )
        queries = load("queries").select_columns(["id", "query"])
        queries = queries.rename_column("query", "text")
        relevant_docs: dict[str, dict[str, int]] = {}
        for row in load("qrels"):
            relevant_docs.setdefault(row["query_id"], {})[row["skill_id"]] = row[
                "relevance"
            ]

        self.dataset = {
            "default": {
                split: RetrievalSplitData(
                    corpus=corpus,
                    queries=queries,
                    relevant_docs=relevant_docs,
                    top_ranked=None,
                )
            }
        }
        self.data_loaded = True
