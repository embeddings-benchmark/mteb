from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TurkishOffensiveLanguageClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TurkishOffensiveLanguageClassification",
        description="Turkish tweets labelled as offensive or not offensive, from the Turkish data of SemEval-2020 Task 12 (offensive language identification). The tweets were collected between 2018 and 2019 and annotated by native speakers; user mentions are replaced by @USER. The test set is a stratified sample of 2,048 tweets from the official test set.",
        reference="https://aclanthology.org/2020.lrec-1.758/",
        dataset={
            "path": "Yusuf0611/TurkishOffensiveLanguageClassification",
            "revision": "25e087941b821073efc4fb276bb471a249cf3dd2",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="f1",
        date=("2018-03-01", "2019-09-30"),
        domains=["Social", "Written"],
        task_subtypes=["Sentiment/Hate speech"],
        # CC BY 2.0 covers the annotations only, not the tweet texts:
        # https://coltekin.github.io/offensive-turkish/
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{coltekin_corpus_2020,
  title = {A Corpus of {T}urkish Offensive Language on Social Media},
  author = {{\c{C}}{\"o}ltekin, {\c{C}}a{\u{g}}r{\i}},
  editor = {Calzolari, Nicoletta  and
      B{\'e}chet, Fr{\'e}d{\'e}ric  and
      Blache, Philippe  and
      Choukri, Khalid  and
      Cieri, Christopher  and
      Declerck, Thierry  and
      Goggi, Sara  and
      Isahara, Hitoshi  and
      Maegaard, Bente  and
      Mariani, Joseph  and
      Mazo, H{\'e}l{\`e}ne  and
      Moreno, Asuncion  and
      Odijk, Jan  and
      Piperidis, Stelios},
  booktitle = {Proceedings of the Twelfth Language Resources and Evaluation Conference},
  month = may,
  year = {2020},
  address = {Marseille, France},
  publisher = {European Language Resources Association},
  url = {https://aclanthology.org/2020.lrec-1.758/},
  pages = {6174--6184},
  language = {eng},
  ISBN = {979-10-95546-34-4},
}
""",
    )

    # As DKHateClassification (Danish data of the same shared task): with the default of 8,
    # multilingual-e5-small scores close to chance level.
    samples_per_label = 16
