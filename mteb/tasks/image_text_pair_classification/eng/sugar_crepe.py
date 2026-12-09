from typing import Any

import datasets

from mteb.abstasks.image.image_text_pair_classification import (
    AbsTaskImageTextPairClassification,
)
from mteb.abstasks.task_metadata import TaskMetadata


class SugarCrepe(AbsTaskImageTextPairClassification):
    images_column_names = ("images",)
    texts_column_names = ("caption", "negative_caption")

    metadata = TaskMetadata(
        name="SugarCrepe",
        description=(
            "Compositionality Evaluation of images to their captions. "
            "Note that 572 of the 7511 pairs (7.6%) have a caption and "
            "negative_caption that are the same words in a different order "
            "(the swap_obj and swap_att subsets of the source benchmark). A "
            "model whose text representation is order-insensitive scores "
            "a tie on those pairs by construction. Tied caption scores do not "
            "earn credit."
        ),
        reference="https://proceedings.neurips.cc/paper_files/paper/2023/hash/63461de0b4cb760fc498e85b18a7fe81-Abstract-Datasets_and_Benchmarks.html",
        dataset={
            "path": "mteb/SUGARCREPE_fmt",
            "revision": "e9e0e3ce40c94023c819d3413edb5d090ec9f0d8",
        },
        type="Compositionality",
        category="i2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="text_acc",
        date=(
            "2022-01-01",
            "2022-12-31",
        ),  # Estimated range for the collection of data
        domains=["Encyclopaedic"],
        task_subtypes=["Caption Pairing"],
        license="mit",
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=r"""
@article{hsieh_sugarcrepe_2024,
  author = {Hsieh, Cheng-Yu and Zhang, Jieyu and Ma, Zixian and Kembhavi, Aniruddha and Krishna, Ranjay},
  journal = {Advances in neural information processing systems},
  title = {Sugarcrepe: Fixing hackable benchmarks for vision-language compositionality},
  volume = {36},
  year = {2024},
}
""",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        """Load dataset from HuggingFace hub"""
        if self.data_loaded:
            return
        self.dataset = datasets.load_dataset(**self.metadata.dataset)
        self.dataset = datasets.DatasetDict({"test": self.dataset["train"]})
        self.dataset_transform()
        self.data_loaded = True
