from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TurkishNewsCategoryClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TurkishNewsCategoryClassification",
        description="Topic classification of 1,150 Turkish news articles (Kemik) into five categories: health, "
        "sports, economy, politics and magazine.",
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
        date=("2003-01-01", "2004-12-31"),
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
