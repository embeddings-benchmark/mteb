from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class YLIMEDAVClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="YLIMEDAVClassification",
        description=(
            "Classify a consumer video from Flickr, with its original soundtrack, into one of ten events such as "
            "a birthday party, a parade or landing a fish. Videos and labels come from YLI-MED, the annotated "
            "event subset of YFCC100M; train and test share no uploader. Most clips have English speech (379 of 425 "
            "test clips); the others have speech in other languages, unintelligible speech or none."
        ),
        reference="https://arxiv.org/abs/1503.04250",
        dataset={
            "path": "mteb/YLIMEDAVClassification",
            "revision": "402c7a81ae4621fb18f69e9c8aec72d5dab53ab9",
        },
        type="VideoClassification",
        category="va2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        # Capture dates ("date taken" in YFCC100M). 3 clips with the placeholder date 1998-08-01 are left out.
        date=("2003-05-09", "2014-04-06"),
        domains=["Activity", "Web"],
        task_subtypes=["Activity recognition"],
        # Annotations: CC0 (YLI-MED). Each video keeps the licence shown on Flickr on 2026-12-19:
        # CC BY-NC-SA 2.0 407, CC BY 2.0 185, CC BY-NC 2.0 176, CC BY-SA 2.0 118.
        # The licence of each video is in the attribution config of the dataset repo.
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        modalities=["video", "audio"],
        sample_creation="found",
        bibtex_citation=r"""
@misc{bernd_yli-med_2015,
  archiveprefix = {arXiv},
  author = {Julia Bernd and Damian Borth and Benjamin Elizalde and Gerald Friedland and Heather Gallagher and Luke Gottlieb and Adam Janin and Sara Karabashlieva and Jocelyn Takahashi and Jennifer Won},
  eprint = {1503.04250},
  primaryclass = {cs.MM},
  title = {The YLI-MED Corpus: Characteristics, Procedures, and Plans},
  url = {https://arxiv.org/abs/1503.04250},
  year = {2015},
}
""",
    )

    input_column_name = ("video", "audio")
    label_column_name: str = "label"
