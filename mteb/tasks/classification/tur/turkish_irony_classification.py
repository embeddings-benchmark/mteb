from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TurkishIronyClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="TurkishIronyClassification",
        description="Irony detection on informal Turkish sentences (IronyTR, 600 sentences). The dataset has a single "
        "split; the v1.1 data revision stores the stratified 80/20 train/test split that TR-MTEB v1 drew with "
        "seed 42.",
        reference="https://github.com/teghub/IronyTR",
        dataset={
            "path": "trmteb/irony-tr",
            "revision": "095abd7e84a95e7ef13e5446a65a196d8301a50e",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="accuracy",
        date=(
            "2019-01-01",
            "2020-03-11",
        ),  # collection period not stated; the data was first published on GitHub on 2020-03-11
        domains=["Social", "Written"],
        task_subtypes=["Sentiment/Hate speech"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@article{ozturk_ironytr_2021,
  author = {Ozturk, Asli Umay and Cemek, Yesim and Karagoz, Pinar},
  journal = {International Journal of Intelligent Information Technologies (IJIIT)},
  number = {4},
  pages = {1--18},
  publisher = {IGI Global},
  title = {IronyTR: Irony Detection in Turkish Informal Texts},
  volume = {17},
  year = {2021},
}
""",
    )
