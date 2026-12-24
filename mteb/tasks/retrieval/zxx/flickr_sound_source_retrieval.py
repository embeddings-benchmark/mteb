from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_CITATION = r"""
@article{thomee_yfcc100m_2016,
  author = {Thomee, Bart and Shamma, David A. and Friedland, Gerald and Elizalde, Benjamin and Ni, Karl and Poland, Douglas and Borth, Damian and Li, Li-Jia},
  journal = {Communications of the ACM},
  number = {2},
  pages = {64--73},
  title = {{YFCC100M}: The New Data in Multimedia Research},
  volume = {59},
  year = {2016},
}
"""


class FlickrSoundSourceI2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FlickrSoundSourceI2VARetrieval",
        description=(
            "Retrieval of videos in which the source shown in a photo can be heard. The query is a "
            "photo of one of 23 sound sources, such as a dog, a church bell or a waterfall. The "
            "relevant documents are Flickr videos with their original sound in which that source is "
            "heard; in about a third of them it is not visible."
        ),
        reference="https://doi.org/10.1145/2812802",
        dataset={
            "path": "mteb/FlickrSoundSourceI2VARetrieval",
            "revision": "38e666168b02dc87439fdc2511e129237c9c228f",
        },
        type="Any2AnyRetrieval",
        category="i2va",
        modalities=["image", "video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        # first and last Flickr upload date of the videos; Open Images gives no dates for the photos
        date=("2008-04-10", "2014-03-29"),
        domains=["Web", "AudioScene"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file, see attribution.csv on the Hub: CC BY 2.0 (267), CC BY-NC-SA 2.0 (82),
        # CC BY-NC 2.0 (46), CC BY-SA 2.0 (18)
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_CITATION,
        prompt={
            "query": "Retrieve videos in which the source shown in the photo can be heard."
        },
    )


class FlickrSoundSourceVA2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FlickrSoundSourceVA2IRetrieval",
        description=(
            "Retrieval of photos that show what can be heard in a video. The query is a Flickr video "
            "with its original sound, in which one of 23 sound sources is heard, such as a dog, a "
            "church bell or a waterfall; in about a third of the videos it is not visible. The "
            "relevant documents are photos of that source."
        ),
        reference="https://doi.org/10.1145/2812802",
        dataset={
            "path": "mteb/FlickrSoundSourceVA2IRetrieval",
            "revision": "28146b3335aa9f1525b0cd9c5adb3ef79b66bb5d",
        },
        type="Any2AnyRetrieval",
        category="va2i",
        modalities=["video", "audio", "image"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        # first and last Flickr upload date of the videos; Open Images gives no dates for the photos
        date=("2008-04-10", "2014-03-29"),
        domains=["Web", "AudioScene"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file, see attribution.csv on the Hub: CC BY 2.0 (267), CC BY-NC-SA 2.0 (82),
        # CC BY-NC 2.0 (46), CC BY-SA 2.0 (18)
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_CITATION,
        prompt={
            "query": "Retrieve photos that show a source that can be heard in the video."
        },
    )
