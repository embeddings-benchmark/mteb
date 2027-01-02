from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_CITATION = r"""
@article{kuznetsova_open_2020,
  author = {Kuznetsova, Alina and Rom, Hassan and Alldrin, Neil and Uijlings, Jasper and Krasin, Ivan and Pont-Tuset, Jordi and Kamali, Shahab and Popov, Stefan and Malloci, Matteo and Kolesnikov, Alexander and Duerig, Tom and Ferrari, Vittorio},
  doi = {10.1007/s11263-020-01316-z},
  journal = {International Journal of Computer Vision},
  number = {7},
  pages = {1956--1981},
  publisher = {Springer Science and Business Media LLC},
  title = {The Open Images Dataset V4: Unified Image Classification, Object Detection, and Visual Relationship Detection at Scale},
  volume = {128},
  year = {2020},
}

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
            "Retrieve Flickr videos in which the source shown in a photo can be heard. There are 23 "
            "sound sources, such as a dog, a church bell or a waterfall. The source is not always "
            "visible in the video."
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
        # the license of each file is in attribution.csv on the Hub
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
            "Retrieve photos of the source that can be heard in a Flickr video. There are 23 sound "
            "sources, such as a dog, a church bell or a waterfall. The source is not always visible "
            "in the video."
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
        # the license of each file is in attribution.csv on the Hub
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_CITATION,
        prompt={
            "query": "Retrieve photos that show a source that can be heard in the video."
        },
    )
