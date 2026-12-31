from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class OpenVideoSameSubjectVT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OpenVideoSameSubjectVT2VRetrieval",
        description=(
            "Retrieve videos of the same kind of animal, vehicle or musical instrument as in a "
            "video, in the situation that a short text asks for, for example a train filmed from "
            "on board. The text does not name the subject. The videos are everyday videos that "
            "people put on Flickr, from YFCC100M."
        ),
        reference="https://arxiv.org/abs/1503.01817",
        dataset={
            "path": "mteb/OpenVideoSameSubjectVT2VRetrieval",
            "revision": "58d36ebefc51e3393c36dae72eada4e2d5847d3b",
        },
        type="Any2AnyRetrieval",
        category="vt2v",
        modalities=["text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2000-12-01", "2014-04-21"),
        domains=["Web"],
        task_subtypes=[],
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@article{thomee_yfcc100m_2016,
  author = {Thomee, Bart and Shamma, David A. and Friedland, Gerald and Elizalde, Benjamin and Ni, Karl and Poland, Douglas and Borth, Damian and Li, Li-Jia},
  journal = {Communications of the ACM},
  number = {2},
  pages = {64--73},
  title = {{YFCC100M}: The New Data in Multimedia Research},
  volume = {59},
  year = {2016},
}
""",
        prompt={
            "query": "Given a video and a text, retrieve videos of the same kind of animal, vehicle or instrument in the situation described by the text."
        },
    )
