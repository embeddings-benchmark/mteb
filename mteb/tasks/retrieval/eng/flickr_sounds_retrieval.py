from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class FlickrSoundsT2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FlickrSoundsT2VARetrieval",
        description=(
            "Text to video-with-audio retrieval on Flickr videos from YFCC100M. The query is the "
            "title and description that the uploader wrote for their own video, and it names "
            "something that can be heard in it, such as singing, barking or a train. The target "
            "is that video with its original soundtrack."
        ),
        reference="https://arxiv.org/abs/1503.01817",
        dataset={
            "path": "mteb/FlickrSoundsT2VARetrieval",
            "revision": "63638a8862ae1f2132f7fbc65ce1a62c6292567d",
        },
        type="Any2AnyRetrieval",
        category="t2va",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2008-04-09", "2014-04-22"),
        domains=["Web", "Social"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "video", "audio"],
        sample_creation="found",
        prompt={
            "query": "Find the video, with its sound, that this description was written for."
        },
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
    )
