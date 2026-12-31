from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class Turkish75NewsClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="Turkish75NewsClassification",
        description="Topic classification of the Kemik 75 News set (75 Turkish news articles, 15 from each of "
        "economy, magazine, health, politics and sports). The dataset has a single split; the v1.1 data revision "
        "stores the stratified 80/20 train/test split that TR-MTEB v1 drew with seed 42, so the test set has 15 "
        "articles.",
        reference="http://www.kemik.yildiz.edu.tr/veri_kumelerimiz.html",
        dataset={
            "path": "trmteb/75haber",
            "revision": "3cad5632abf522103a38e4c2509d1b672c84e065",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="accuracy",
        date=(
            "2003-01-01",
            "2003-12-19",
        ),  # collection period not stated; the source was last updated on 2003-12-19
        domains=["News", "Written"],
        task_subtypes=["Topic classification"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{amasyal_automatic_2004,
  author = {Amasyal{\i}, M. F. and Y{\i}ld{\i}r{\i}m, T.},
  booktitle = {Proceedings of the IEEE 12th Signal Processing and Communications Applications Conference (SIU 2004)},
  doi = {10.1109/SIU.2004.1338299},
  pages = {224--226},
  title = {Automatic text categorization of news articles},
  year = {2004},
}
""",
    )
