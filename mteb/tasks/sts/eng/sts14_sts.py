from mteb.abstasks.sts import AbsTaskSTS
from mteb.abstasks.task_metadata import TaskMetadata


class STS14STS(AbsTaskSTS):
    metadata = TaskMetadata(
        name="STS14",
        dataset={
            "path": "mteb/sts14-sts",
            "revision": "6031580fec1f6af667f0bd2da0a551cf4f0b2375",
        },
        description="SemEval STS 2014 dataset. Currently only the English dataset",
        reference="https://aclanthology.org/S14-2010",
        type="STS",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="cosine_spearman",
        date=("2012-01-01", "2012-08-31"),
        domains=["Blog", "Web", "Spoken"],
        task_subtypes=["Sentiment/Hate speech"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{agirre_semeval-2014_2014,
  address = {Dublin, Ireland},
  author = {Agirre, Eneko  and
Banea, Carmen  and
Cardie, Claire  and
Cer, Daniel  and
Diab, Mona  and
Gonzalez-Agirre, Aitor  and
Guo, Weiwei  and
Mihalcea, Rada  and
Rigau, German  and
Wiebe, Janyce},
  booktitle = {Proceedings of the 8th {I}nternational {W}orkshop on {S}emantic {E}valuation ({S}em{E}val 2014)},
  doi = {10.3115/v1/S14-2010},
  editor = {Nakov, Preslav  and
Zesch, Torsten},
  month = aug,
  pages = {81--91},
  publisher = {Association for Computational Linguistics},
  title = {{S}em{E}val-2014 Task 10: Multilingual Semantic Textual Similarity},
  url = {https://aclanthology.org/S14-2010/},
  year = {2014},
}
""",
    )

    min_score = 0
    max_score = 5
