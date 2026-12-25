from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TurkishNewsCategoryClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TurkishNewsCategoryClassification",
        description="Topic classification of the Kemik 1150 News set (1,150 Turkish news articles, 230 from each of "
        "health, sports, economy, politics and magazine), split into 750 train, 150 validation and 250 test articles.",
        reference="http://www.kemik.yildiz.edu.tr/veri_kumelerimiz.html",
        dataset={
            "path": "trmteb/news-cat",
            "revision": "a4b98d6fbfe33318d197d87f2c9154339dedd497",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="accuracy",
        date=(
            "2003-01-01",
            "2004-08-12",
        ),  # collection period not stated; the source was last updated on 2004-08-12
        domains=["News", "Written"],
        task_subtypes=["Topic classification"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{amasyal_measurement_2009,
  author = {Amasyal{\i}, M. Fatih and Beken, Aytun{\c{c}}},
  booktitle = {2009 IEEE 17th Signal Processing and Communications Applications Conference},
  doi = {10.1109/SIU.2009.5136317},
  pages = {1--4},
  title = {Measurement of {T}urkish word semantic similarity and text categorization application},
  year = {2009},
}
""",
    )
