from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_CITATION = r"""
@misc{thawakar_covr-r_2026,
  archiveprefix = {arXiv},
  author = {Omkar Thawakar and Dmitry Demidov and Vaishnav Potlapalli and Sai Prasanna Teja Reddy Bogireddy and Viswanatha Reddy Gajjala and Alaa Mostafa Lasheen and Rao Muhammad Anwer and Fahad Khan},
  eprint = {2603.20190},
  primaryclass = {cs.CV},
  title = {CoVR-R:Reason-Aware Composed Video Retrieval},
  url = {https://arxiv.org/abs/2603.20190},
  year = {2026},
}
"""


class CoVRRVT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CoVRRVT2VRetrieval",
        description=(
            "CoVR-R is a reasoning-aware benchmark for composed video retrieval. "
            "Given a reference video and a textual modification, the goal is to "
            "retrieve the correct target video that reflects the requested change "
            "and its implied visual consequences."
        ),
        reference="https://arxiv.org/abs/2603.20190",
        dataset={
            "path": "whybe-choi/CoVRRVT2VRetrieval",
            "revision": "c4c64ba85adf72c1577fcb693dee0b1aa1ac8080",
        },
        type="Any2AnyRetrieval",
        category="vt2v",
        modalities=["video", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="recall_at_5",
        date=("2026-03-20", "2026-03-20"),
        domains=["Web", "Activity"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="apache-2.0",
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_CITATION,
    )


class CoVRRVT2VHardNegatives(AbsTaskRetrieval):
    ignore_identical_ids = True
    metadata = TaskMetadata(
        name="CoVRRVT2VHardNegatives",
        description=(
            "A smaller version of CoVRRVT2VRetrieval with 500 random queries that each have a"
            " different reference video. The corpus has their relevant videos and the top 3 "
            "videos of seven embedding models for each query (2,598 of 4,425 videos). The "
            "reference video of a query is not counted as a result for that query."
        ),
        reference="https://arxiv.org/abs/2603.20190",
        dataset={
            "path": "mteb/CoVRRVT2VHardNegatives",
            "revision": "5620705c0083659b728525259f1b30f296f1e80e",
        },
        type="Any2AnyRetrieval",
        category="vt2v",
        modalities=["video", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2026-03-20", "2026-03-20"),
        domains=["Web", "Activity"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="apache-2.0",
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_CITATION,
        adapted_from=["CoVRRVT2VRetrieval"],
    )
