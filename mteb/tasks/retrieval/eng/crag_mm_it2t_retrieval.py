from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class CRAGMMIT2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CRAGMMIT2TRetrieval",
        description=(
            "Find the answer to a question about a photo taken with smart glasses. The questions point at something "
            "in the photo ('what is the horsepower of this car?') and the documents are the answer sentences of the "
            "CRAG-MM benchmark, which usually name the subject. Only part of the CRAG-MM questions is used: those "
            "whose words do not single out the answer without the photo."
        ),
        reference="https://arxiv.org/abs/2510.26160",
        dataset={
            "path": "mteb/CRAGMMIT2TRetrieval",
            "revision": "f24bb199522aace7fc9b756b96fe70971699824b",
        },
        type="Any2AnyRetrieval",
        category="it2t",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # the few photos with a capture time are from February and March 2025, the last dataset update is from May 2025
        date=("2025-02-21", "2025-05-26"),
        domains=["Encyclopaedic", "Web"],
        task_subtypes=["Image Text Retrieval", "Question answering"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@misc{wang_cragmm_2025,
  archiveprefix = {arXiv},
  author = {Jiaqi Wang and Xiao Yang and Kai Sun and Parth Suresh and Sanat Sharma and Adam Czyzewski and Derek Andersen and Surya Appini and Arkav Banerjee and Sajal Choudhary and Shervin Ghasemlou and Ziqiang Guan and Akil Iyer and Haidar Khan and Lingkun Kong and Roy Luo and Tiffany Ma and Zhen Qiao and David Tran and Wenfang Xu and Skyler Yeatman and Chen Zhou and Gunveer Gujral and Yinglong Xia and Shane Moon and Nicolas Scheffer and Nirav Shah and Eun Chang and Yue Liu and Florian Metze and Tammy Stark and Zhaleh Feizollahi and Andrea Jessee and Mangesh Pujari and Ahmed Aly and Babak Damavandi and Rakesh Wanga and Anuj Kumar and Rohit Patel and Wen-tau Yih and Xin Luna Dong},
  eprint = {2510.26160},
  primaryclass = {cs.CV},
  title = {CRAG-MM: Multi-modal Multi-turn Comprehensive RAG Benchmark},
  url = {https://arxiv.org/abs/2510.26160},
  year = {2025},
}
""",
        prompt={
            "query": "Given a photo and a question about it, retrieve the answer to the question."
        },
        superseded_by="CRAGMMIT2TRetrieval.v2",
    )


class CRAGMMIT2TRetrievalV2(CRAGMMIT2TRetrieval):
    metadata = CRAGMMIT2TRetrieval.metadata.model_copy(
        update={
            "name": "CRAGMMIT2TRetrieval.v2",
            "description": CRAGMMIT2TRetrieval.metadata.description
            + " Version 2 uses the questions and answers that two models agree on.",
            "dataset": {
                "path": "mteb/CRAGMMIT2TRetrieval",
                "revision": "1d8ff0021e800c6412e988a4a73a61e9885b766e",
            },
            "adapted_from": ["CRAGMMIT2TRetrieval"],
            "superseded_by": None,
        }
    )
