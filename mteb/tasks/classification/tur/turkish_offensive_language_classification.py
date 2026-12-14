from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TurkishOffensiveLanguageClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TurkishOffensiveLanguageClassification",
        description="Offensive language identification on Turkish tweets (the Turkish data of SemEval-2020 Task 12, OffenseTR): "
        "classify a tweet as offensive or not offensive.",
        reference="https://sites.google.com/site/offensevalsharedtask/offenseval-2020",
        dataset={
            "path": "trmteb/offenseval",
            "revision": "30758a835f2ad873936a18866e899cbe19785ee2",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="accuracy",
        date=("2018-03-01", "2019-09-30"),
        domains=["Social", "Written"],
        task_subtypes=["Sentiment/Hate speech"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{coltekincagr_corpus_2020,
  address = {Marseille, France},
  author = {{\c{C}}{\"o}ltekin, {\c{C}}a{\u{g}}r{\i}},
  booktitle = {Proceedings of the Twelfth Language Resources and Evaluation Conference},
  pages = {6174--6184},
  publisher = {European Language Resources Association},
  title = {A Corpus of {T}urkish Offensive Language on Social Media},
  year = {2020},
}
""",
    )
