from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class CMAObjectCultureImageTextClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="CMAObjectCultureImageTextClassification",
        description=(
            "Classify which of 15 regions the Cleveland Museum of Art attributes an object to, from the museum's "
            "photograph of the object and its catalogue title and technique, with region names masked in the text. "
            "The objects (ceramics, metalwork, textiles, sculpture and others) come from the museum's CC0 Open Access "
            "collection."
        ),
        reference="https://openaccess-api.clevelandart.org/",
        dataset={
            "path": "mteb/CMAObjectCultureImageTextClassification",
            "revision": "535ccc5789bb159656a8bbc31097607a011ce8f2",
        },
        type="ImageClassification",
        category="it2c",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("1914-01-01", "2026-12-17"),
        domains=["Encyclopaedic", "Written"],
        task_subtypes=["Object recognition"],
        license="cc0-1.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{theclevelandmuseumofart_cleveland_2019,
  author = {{The Cleveland Museum of Art}},
  howpublished = {\url{https://github.com/ClevelandMuseumArt/openaccess}},
  title = {Cleveland Museum of Art Open Access},
  year = {2019},
}
""",
        prompt="Identify the cultural region the museum attributes this object to, from its photograph and its catalogue title and technique.",
    )

    input_column_name = ("image", "text")
    samples_per_label = 16
    n_experiments = 5
