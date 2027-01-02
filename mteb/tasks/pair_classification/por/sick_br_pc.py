from mteb.abstasks.pair_classification import AbsTaskPairClassification
from mteb.abstasks.task_metadata import TaskMetadata


class SickBrPC(AbsTaskPairClassification):
    metadata = TaskMetadata(
        name="SICK-BR-PC",
        dataset={
            "path": "eduagarcia/sick-br",
            "revision": "0cdfb1d51ef339011c067688a3b75b82f927c097",
        },
        description="SICK-BR is a Portuguese inference corpus, human translated from SICK",
        reference="https://linux.ime.usp.br/~thalen/SICK_PT.pdf",
        type="PairClassification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["por-Latn"],
        main_score="max_ap",
        date=("2018-01-01", "2018-09-01"),  # rough estimate
        domains=["Web", "Written"],
        task_subtypes=["Textual Entailment"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="human-translated and localized",
        bibtex_citation=r"""
@inproceedings{real_sick-br_2018,
  author = {Real, Livy
and Rodrigues, Ana
and Vieira e Silva, Andressa
and Albiero, Beatriz
and Thalenberg, Bruna
and Guide, Bruno
and Silva, Cindy
and de Oliveira Lima, Guilherme
and C{\^a}mara, Igor C. S.
and Stanojevi{\'{c}}, Milo{\v{s}}
and Souza, Rodrigo
and de Paiva, Valeria},
  booktitle = {{Computational Processing of the Portuguese Language. PROPOR 2018.}},
  doi = {10.1007/978-3-319-99722-3_31},
  isbn = {978-3-319-99722-3},
  title = {{SICK-BR: A Portuguese Corpus for Inference}},
  year = {2018},
}
""",
        superseded_by="SICK-BR-PC.v2",
    )

    def dataset_transform(
        self,
        num_proc: int | None = None,
    ):
        _dataset = {}

        # Do not process the subsets we won't use
        self.dataset.pop("train")
        self.dataset.pop("validation")

        self.dataset = self.stratified_subsampling(
            self.dataset,
            seed=self.seed,
            splits=self.metadata.eval_splits,
            label="entailment_label",
        )

        for split in self.metadata.eval_splits:
            # keep labels 0=entailment and 2=contradiction, and map them as 1 and 0 for binary classification
            hf_dataset = self.dataset[split].filter(
                lambda x: x["entailment_label"] in [0, 2]  # noqa: PLR6201
            )
            hf_dataset = hf_dataset.map(
                lambda example: {"label": 0 if example["entailment_label"] == 2 else 1}
            )
            _dataset[split] = [
                {
                    "sentence1": hf_dataset["sentence_A"],
                    "sentence2": hf_dataset["sentence_B"],
                    "labels": hf_dataset["label"],
                }
            ]
        self.dataset = _dataset


class SickBrPCV2(AbsTaskPairClassification):
    metadata = SickBrPC.metadata.model_copy(
        update={
            "name": "SICK-BR-PC.v2",
            "description": SickBrPC.metadata.description
            + ". Version 2 scores entailment (1) against contradiction (0); version 1 read the label ids in the wrong order and scored contradiction (1) against neutral (0). For details, see [issue](https://github.com/embeddings-benchmark/mteb/issues/6642).",
            "adapted_from": ["SICK-BR-PC"],
            "superseded_by": None,
        }
    )

    def dataset_transform(
        self,
        num_proc: int | None = None,
    ):
        # Do not process the subsets we won't use
        self.dataset.pop("train")
        self.dataset.pop("validation")

        self.dataset = self.stratified_subsampling(
            self.dataset,
            seed=self.seed,
            splits=self.metadata.eval_splits,
            label="entailment_label",
        )
        test = self.dataset["test"]

        label_feature = test.features["entailment_label"]
        entailment = label_feature.str2int("ENTAILMENT")
        contradiction = label_feature.str2int("CONTRADICTION")

        test = test.filter(
            lambda x: x["entailment_label"] in {entailment, contradiction}
        )
        self.dataset = {
            "test": [
                {
                    "sentence1": test["sentence_A"],
                    "sentence2": test["sentence_B"],
                    "labels": [int(x == entailment) for x in test["entailment_label"]],
                }
            ]
        }
