from mteb.abstasks.sts import AbsTaskSTS
from mteb.abstasks.task_metadata import TaskMetadata


class STS16STS(AbsTaskSTS):
    metadata = TaskMetadata(
        name="STS16",
        dataset={
            "path": "mteb/sts16-sts",
            "revision": "4d8694f8f0e0100860b497b999b3dbed754a0513",
        },
        description="SemEval-2016 Task 1",
        reference="https://aclanthology.org/S16-1081",
        type="STS",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="cosine_spearman",
        date=("2015-10-01", "2015-12-31"),
        domains=["Blog", "Web", "Spoken"],
        task_subtypes=["Sentiment/Hate speech"],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{agirre_semeval-2016_2016,
  address = {San Diego, California},
  author = {Agirre, Eneko  and
Banea, Carmen  and
Cer, Daniel  and
Diab, Mona  and
Gonzalez-Agirre, Aitor  and
Mihalcea, Rada  and
Rigau, German  and
Wiebe, Janyce},
  booktitle = {Proceedings of the 10th {I}nternational {W}orkshop on {S}emantic {E}valuation ({S}em{E}val-2016)},
  doi = {10.18653/v1/S16-1081},
  editor = {Bethard, Steven  and
Carpuat, Marine  and
Cer, Daniel  and
Jurgens, David  and
Nakov, Preslav  and
Zesch, Torsten},
  month = jun,
  pages = {497--511},
  publisher = {Association for Computational Linguistics},
  title = {{S}em{E}val-2016 Task 1: Semantic Textual Similarity, Monolingual and Cross-Lingual Evaluation},
  url = {https://aclanthology.org/S16-1081/},
  year = {2016},
}
""",
    )

    min_score = 0
    max_score = 5
