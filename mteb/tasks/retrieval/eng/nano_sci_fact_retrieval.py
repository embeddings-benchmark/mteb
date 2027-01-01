from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class NanoSciFactRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="NanoSciFactRetrieval",
        description="NanoSciFact is a smaller subset of SciFact, which verifies scientific claims using evidence from the research literature containing scientific paper abstracts.",
        reference="https://github.com/allenai/scifact",
        dataset={
            "path": "mteb/NanoSciFactRetrieval",
            "revision": "8c5f7bbe90bb865f46c67710221afa7d9096251b",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["train"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=["2018-01-01", "2018-12-31"],
        domains=["Academic", "Medical", "Written"],
        task_subtypes=["Claim verification"],
        license="cc-by-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{wadden_fact_2020,
  address = {Online},
  author = {Wadden, David  and
Lin, Shanchuan  and
Lo, Kyle  and
Wang, Lucy Lu  and
van Zuylen, Madeleine  and
Cohan, Arman  and
Hajishirzi, Hannaneh},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing ({EMNLP})},
  doi = {10.18653/v1/2020.emnlp-main.609},
  editor = {Webber, Bonnie  and
Cohn, Trevor  and
He, Yulan  and
Liu, Yang},
  month = nov,
  pages = {7534--7550},
  publisher = {Association for Computational Linguistics},
  title = {Fact or Fiction: Verifying Scientific Claims},
  url = {https://aclanthology.org/2020.emnlp-main.609/},
  year = {2020},
}
""",
        prompt={
            "query": "Given a scientific claim, retrieve documents that support or refute the claim"
        },
        adapted_from=["SciFact"],
    )
