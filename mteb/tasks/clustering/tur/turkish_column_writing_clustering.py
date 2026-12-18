from mteb.abstasks.clustering_legacy import AbsTaskClusteringLegacy
from mteb.abstasks.task_metadata import TaskMetadata


class TurkishColumnWritingClustering(AbsTaskClusteringLegacy):
    metadata = TaskMetadata(
        name="TurkishColumnWritingClustering",
        description="Clustering of Turkish newspaper columns by author (Kemik 630 column writings: 18 authors with "
        "35 columns each). The test split holds 10 cluster sets, as in TR-MTEB v1.",
        reference="https://hackmd.io/@data-tdd/HJPOie2Tc",
        dataset={
            "path": "trmteb/630koseyazisi_p2p",
            "revision": "5b0cbd9e93448c4c7d7479483a578d8eb8fa1285",
        },
        type="Clustering",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="v_measure",
        date=(
            "2000-01-01",
            "2005-12-23",
        ),  # collection period not stated; the source was last updated on 2005-12-23
        domains=["News", "Written"],
        task_subtypes=[],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{amasyal_automatic_2006,
  author = {Amasyal{\i}, M. F. and Diri, B.},
  booktitle = {Natural Language Processing and Information Systems (NLDB 2006)},
  publisher = {Springer},
  series = {Lecture Notes in Computer Science},
  title = {Automatic {T}urkish Text Categorization in Terms of Author, Genre and Gender},
  volume = {3999},
  year = {2006},
}
""",
    )
