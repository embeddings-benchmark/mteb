from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class SudanMMImageAudioClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="SudanMMImageAudioClassification",
        description=(
            "Classify a photo of everyday life in Sudan, given together with a "
            "spoken Sudanese Arabic caption of that photo recorded by a human "
            "speaker, into one of 9 thematic categories (for example "
            "marketplaces, food and drinks, agriculture and livestock). Built "
            "from the labelled photos of Sudan-MM that have a spoken caption, "
            "which four teams contributed to a 2025 shared task. The "
            "category labels were assigned by the contributing teams and "
            "normalised by the organisers, so the classes overlap and the "
            "label noise is high."
        ),
        reference="https://huggingface.co/datasets/IndabaXSudan/Sudan-MM",
        dataset={
            "path": "omkar334/SudanMM-ImageAudio-Classification-MTEB",
            "revision": "b6127b167a43036b433a665e3cf7771217444b6d",
        },
        type="ImageClassification",
        category="ia2c",
        modalities=["image", "audio"],
        eval_splits=["test"],
        eval_langs=["apd-Arab"],
        main_score="accuracy",
        date=("2025-01-01", "2025-12-31"),
        domains=["Scene", "Spoken"],
        task_subtypes=["Scene recognition"],
        license="apache-2.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@dataset{sudan-mmorganizers_sudan-mm_2025,
  author = {{Sudan-MM Organizers}},
  license = {Apache-2.0},
  title = {Sudan-MM: A Multimodal Dataset of Sudanese Arabic},
  url = {https://huggingface.co/datasets/IndabaXSudan/Sudan-MM},
  year = {2025},
}
""",
    )
    input_column_name = ("image", "audio")
    label_column_name: str = "label"
