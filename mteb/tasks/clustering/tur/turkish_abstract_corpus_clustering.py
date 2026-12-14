from mteb.abstasks.clustering_legacy import AbsTaskClusteringLegacy
from mteb.abstasks.task_metadata import TaskMetadata


class TurkishAbstractCorpusClustering(AbsTaskClusteringLegacy):
    metadata = TaskMetadata(
        name="TurkishAbstractCorpusClustering",
        description="Clustering of Turkish academic abstracts by scientific discipline (TS Abstract Corpus, "
        "6,234 categorized abstracts). The test split holds 10 cluster sets, as in TR-MTEB v1.",
        reference="https://huggingface.co/datasets/trmteb/ts_abstract_corpus_p2p",
        dataset={
            "path": "trmteb/ts_abstract_corpus_p2p",
            "revision": "e5e88437845051fbececcf908781ba765fe761b3",
        },
        type="Clustering",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="v_measure",
        date=(
            "2000-01-01",
            "2014-12-31",
        ),  # collection period not stated; best guess up to the corpus publication year
        domains=["Academic", "Written"],
        task_subtypes=["Thematic clustering"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{ozturk_turkish_2014,
  author = {{\"O}zt{\"u}rk, S. and Sankur, B. and G{\"u}ng{\"o}r, T. and Y{\i}lmaz, M. B. and K{\"o}ro{\u{g}}lu, B. and A{\u{g}}{\i}n, O. and Ahat, M.},
  booktitle = {2014 22nd Signal Processing and Communications Applications Conference (SIU)},
  pages = {1395--1398},
  publisher = {IEEE},
  title = {Turkish labeled text corpus},
  year = {2014},
}
""",
    )
