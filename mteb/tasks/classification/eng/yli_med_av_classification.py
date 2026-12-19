from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class YLIMEDAVClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="YLIMEDAVClassification",
        description=(
            "Classify a consumer video from Flickr, with its original soundtrack, into one of ten events such as "
            "a birthday party, a parade or landing a fish. Videos and labels come from YLI-MED, the annotated "
            "event subset of YFCC100M; train and test share no uploader."
        ),
        reference="https://arxiv.org/abs/1503.04250",
        dataset={
            "path": "mteb/YLIMEDAVClassification",
            "revision": "9e84bb14e3aaf82df178e27a212c88db263088a4",
        },
        type="VideoClassification",
        category="va2c",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2008-04-09", "2014-04-08"),
        domains=["Activity", "Web"],
        task_subtypes=["Activity recognition"],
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
