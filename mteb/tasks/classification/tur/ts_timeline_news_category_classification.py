from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TSTimelineNewsCategoryClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TSTimelineNewsCategoryClassification",
        description="Topic classification of sentences from the TS TimeLine News Category corpus, news harvested "
        "from Turkish online newspapers over 1998-2016 and labelled with 12 categories.",
        reference="https://hackmd.io/@data-tdd/BkXpTWxDK",
        dataset={
            "path": "trmteb/ts_timeline_news_category",
            "revision": "25e5aa7ad635f834a6c65549eaf2f265df74304c",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="accuracy",
        date=("1998-01-01", "2016-12-31"),
        domains=["News", "Written"],
        task_subtypes=["Topic classification"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@incollection{sezer_buyuk_2020,
  address = {Konya},
  author = {Sezer, B. and Sezer, T.},
  booktitle = {{\.I}leti{\c{s}}im {\c{C}}al{\i}{\c{s}}malar{\i} ve Kad{\i}n},
  editor = {Arslan, E.},
  pages = {17--46},
  publisher = {Literat{\"u}rk Academia},
  title = {B{\"u}y{\"u}k veride ``kad{\i}n'' s{\"o}zc{\"u}{\u{g}}{\"u}n{\"u}n e{\c{s}}dizim {\"o}r{\"u}nt{\"u}s{\"u}},
  year = {2020},
}
""",
    )
