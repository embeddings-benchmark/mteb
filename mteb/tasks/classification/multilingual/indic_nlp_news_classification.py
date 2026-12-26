from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

_LANGUAGES = {
    "gu": ["guj-Gujr"],
    "kn": ["kan-Knda"],
    "mal": ["mal-Mlym"],
    "mr": ["mar-Deva"],
    "tel": ["tel-Telu"],
    "ori": ["ori-Orya"],
    "pa": ["pan-Guru"],
    "ta": ["tam-Taml"],
}


def _transform(task: AbsTaskClassification) -> None:
    for lang in task.hf_subsets:
        task.dataset[lang] = task.dataset[lang].rename_columns(
            {"news": "text", "class": "label"}
        )
        if lang == "pa":
            task.dataset[lang] = task.dataset[lang].remove_columns("headline")
        if task.dataset[lang]["test"].num_rows > 2048:
            task.dataset[lang] = task.stratified_subsampling(
                task.dataset[lang],
                seed=task.seed,
                splits=["test"],
            )


class IndicNLPNewsClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="IndicNLPNewsClassification",
        dataset={
            "path": "Sakshamrzt/IndicNLP-Multilingual",
            "revision": "3f23bd4a622a462adfb6989419cfadf7dc778f25",
        },
        description="A News classification dataset in multiple Indian regional languages.",
        reference="https://github.com/AI4Bharat/indicnlp_corpus#indicnlp-news-article-classification-dataset",
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=_LANGUAGES,
        main_score="accuracy",
        date=("2020-09-01", "2022-04-09"),
        domains=["News", "Written"],
        dialect=[],
        task_subtypes=["Topic classification"],
        license="cc-by-nc-4.0",
        annotations_creators="expert-annotated",
        sample_creation="found",
        superseded_by="IndicNLPNewsClassification.v2",
        bibtex_citation=r"""
@article{kunchukuttan_ai4bharat-indicnlp_2020,
  author = {Anoop Kunchukuttan and Divyanshu Kakwani and Satish Golla and Gokul N.C. and Avik Bhattacharyya and Mitesh M. Khapra and Pratyush Kumar},
  journal = {arXiv preprint arXiv:2005.00085},
  title = {AI4Bharat-IndicNLP Corpus: Monolingual Corpora and Word Embeddings for Indic Languages},
  year = {2020},
}
""",
    )

    def dataset_transform(self, num_proc: int | None = None):
        _transform(self)


class IndicNLPNewsClassificationV2(AbsTaskClassification):
    metadata = TaskMetadata(
        name="IndicNLPNewsClassification.v2",
        dataset={
            "path": "cidcodes/indicnlp-news-classification",
            "revision": "65859a8c9f5367b07990b357fc25925740cb6589",
        },
        description=(
            "A News classification dataset in multiple Indian regional languages. This version replaces the `gu` "
            "subset, which held Telugu articles, with the original Gujarati data, and removes empty and duplicate "
            "texts and test texts that also occur in the train split."
        ),
        reference="https://github.com/AI4Bharat/indicnlp_corpus#indicnlp-news-article-classification-dataset",
        type="Classification",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=_LANGUAGES,
        main_score="accuracy",
        date=("2020-09-01", "2022-04-09"),
        domains=["News", "Written"],
        dialect=[],
        task_subtypes=["Topic classification"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="expert-annotated",
        sample_creation="found",
        bibtex_citation=r"""
@article{kunchukuttan_ai4bharat-indicnlp_2020,
  author = {Anoop Kunchukuttan and Divyanshu Kakwani and Satish Golla and Gokul N.C. and Avik Bhattacharyya and Mitesh M. Khapra and Pratyush Kumar},
  journal = {arXiv preprint arXiv:2005.00085},
  title = {AI4Bharat-IndicNLP Corpus: Monolingual Corpora and Word Embeddings for Indic Languages},
  year = {2020},
}
""",
        adapted_from=["IndicNLPNewsClassification"],
    )

    def dataset_transform(self, num_proc: int | None = None):
        _transform(self)
