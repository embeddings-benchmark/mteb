from typing import Any

from datasets import load_dataset

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class BasqueHeadlinesTopicClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="BasqueHeadlinesTopicClassification",
        description="Basque news headlines (short article descriptions) from the weekly Argia, classified into 12 topics. This is BHTC v2 from BasqueGLUE, without headlines that are only a period and without validation and test headlines that are also in train.",
        reference="https://aclanthology.org/2022.lrec-1.172/",
        dataset={
            "path": "orai-nlp/basqueGLUE",
            "revision": "2d8b17afeee558631b005212c9e1d02026ba93ed",
        },
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eus-Latn"],
        main_score="accuracy",
        date=("2012-01-01", "2019-12-31"),  # inferred from dates in the texts
        domains=["News", "Written"],
        task_subtypes=["Topic classification"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{agerri_give_2020,
  address = {Marseille, France},
  archiveprefix = {arXiv},
  author = {Agerri, Rodrigo  and
San Vicente, I{\~n}aki  and
Campos, Jon Ander  and
Barrena, Ander  and
Saralegi, Xabier  and
Soroa, Aitor  and
Agirre, Eneko},
  booktitle = {Proceedings of the Twelfth Language Resources and Evaluation Conference},
  eprint = {2004.00033},
  month = may,
  pages = {4781--4788},
  publisher = {European Language Resources Association},
  title = {Give your Text Representation Models some Love: the Case for Basque},
  url = {https://aclanthology.org/2020.lrec-1.588/},
  year = {2020},
}

@inproceedings{urbizu_basqueglue_2022,
  address = {Marseille, France},
  author = {Urbizu, Gorka  and
San Vicente, I{\~n}aki  and
Saralegi, Xabier  and
Agerri, Rodrigo  and
Soroa, Aitor},
  booktitle = {Proceedings of the Thirteenth Language Resources and Evaluation Conference},
  month = jun,
  pages = {1603--1612},
  publisher = {European Language Resources Association},
  title = {BasqueGLUE: A Natural Language Understanding Benchmark for Basque},
  url = {https://aclanthology.org/2022.lrec-1.172/},
  year = {2022},
}
""",
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        # the main branch needs a loading script, so this reads the Hub's parquet
        # conversion, in which "bhtc" is a folder rather than a config
        self.dataset = load_dataset(
            **self.metadata.dataset, data_dir="bhtc", num_proc=num_proc
        )
        self.dataset_transform(num_proc=num_proc)
        self.data_loaded = True

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        self.dataset = self.dataset.filter(lambda x: x["text"].strip() != ".")
        train_texts = {text.strip() for text in self.dataset["train"]["text"]}
        for split in ("validation", "test"):
            self.dataset[split] = self.dataset[split].filter(
                lambda x: x["text"].strip() not in train_texts
            )
