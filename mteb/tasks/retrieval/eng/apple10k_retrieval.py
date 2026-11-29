from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class Apple10KRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="Apple10KRetrieval",
        description="A financial retrieval task built from FinQABench, a question answering benchmark over Apple's 2022 Form 10-K filing. Each query is a question about the filing (e.g., 'What are the potential changes to the Company's effective tax rates?') that was generated automatically and then checked by two human annotators, and the corpus contains the passages of the filing the questions were written from. The task is to retrieve the passage that answers the question. This is FinQABench, as used in FinMTEB, with each passage kept once in the corpus and one query whose passage is a 15-character fragment removed. Scores are not directly comparable to FinMTEB's because the data was rebuilt from the upstream source.",
        reference="https://huggingface.co/datasets/lighthouzai/finqabench",
        dataset={
            "path": "9mark9/Apple10KRetrieval",
            "revision": "d4026d07d2fb80ee5be581c36362ca64cf515b48",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2021-09-26", "2022-10-28"),
        domains=["Financial", "Written"],
        task_subtypes=["Question answering"],
        license="apache-2.0",
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="LM-generated and verified",
        bibtex_citation=r"""
@misc{lighthouz2024finqabench,
  author = {{Lighthouz AI}},
  howpublished = {\url{https://huggingface.co/datasets/lighthouzai/finqabench}},
  title = {FinQABench: A New QA Benchmark for Finance applications},
  year = {2024},
}
""",
        prompt={
            "query": "Given a question about a company's annual report, retrieve the passage of the report that answers the question"
        },
    )
