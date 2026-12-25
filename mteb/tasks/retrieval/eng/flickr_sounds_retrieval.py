from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class FlickrSoundsT2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FlickrSoundsT2VARetrieval",
        description=(
            "Text to video-with-audio retrieval on Flickr videos from YFCC100M. The query is the "
            "title and description that the uploader wrote for their own video; it was selected "
            "because it mentions a sound, such as singing, barking or a train. The target is that "
            "video with its original soundtrack."
        ),
        reference="https://doi.org/10.1145/2812802",
        dataset={
            "path": "mteb/FlickrSoundsT2VARetrieval",
            "revision": "8b356afb564739165ad0d14e776c92f4e27621b1",
        },
        type="Any2AnyRetrieval",
        category="t2va",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # first and last Flickr upload date of the videos (YFCC100M "dateuploaded")
        date=("2008-04-09", "2014-04-22"),
        domains=["Web", "Social"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per item (see the attribution config): CC BY-NC-SA 2.0 (575), CC BY 2.0 (270), CC BY-NC 2.0 (247),
        # CC BY-SA 2.0 (155), CC0 1.0 (1), Public Domain Mark 1.0 (1)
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
