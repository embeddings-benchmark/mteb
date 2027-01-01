from typing import ClassVar

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class SkinLesionImageTextClassification(AbsTaskClassification):
    input_column_name: ClassVar[tuple[str, str]] = ("image", "text")
    label_column_name: str = "label"
    samples_per_label: int = 64
    n_experiments: int = 5

    metadata = TaskMetadata(
        name="SkinLesionImageTextClassification",
        description=(
            "Name the skin lesion (one of six diagnoses, such as nevus or basal cell carcinoma) from a smartphone "
            "photo and a short note with the patient's age, the body part and symptoms such as itching or bleeding. "
            "The patients in the test split are not in the training split."
        ),
        reference="https://doi.org/10.17632/zr7vgbcyr2.1",
        dataset={
            "path": "mteb/SkinLesionImageTextClassification",
            "revision": "bb71cb8854f5edc563b6bb2c37b49a0565d354bd",
        },
        type="ImageClassification",
        category="it2c",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2018-01-01", "2019-12-31"),
        domains=["Medical", "Written"],
        task_subtypes=[],
        license="cc-by-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@article{pacheco_padufes20_2020,
  author = {Pacheco, Andre G.C. and Lima, Gustavo R. and Salomão, Amanda S. and Krohling, Breno and Biral, Igor P. and de Angelo, Gabriel G. and Alves Jr, Fábio C.R. and Esgario, José G.M. and Simora, Alana C. and Castro, Pedro B.C. and Rodrigues, Felipe B. and Frasson, Patricia H.L. and Krohling, Renato A. and Knidel, Helder and Santos, Maria C.S. and do Espírito Santo, Rachel B. and Macedo, Telma L.S.G. and Canuto, Tania R.P. and de Barros, Luíz F.S.},
  doi = {10.1016/j.dib.2020.106221},
  issn = {2352-3409},
  journal = {Data in Brief},
  month = oct,
  pages = {106221},
  publisher = {Elsevier BV},
  title = {PAD-UFES-20: A skin lesion dataset composed of patient data and clinical images collected from smartphones},
  url = {http://dx.doi.org/10.1016/j.dib.2020.106221},
  volume = {32},
  year = {2020},
}
""",
        prompt="Classify the skin lesion by diagnosis, based on the photo and the note.",
    )
