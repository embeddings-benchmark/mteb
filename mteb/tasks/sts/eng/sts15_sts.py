from mteb.abstasks.sts import AbsTaskSTS
from mteb.abstasks.task_metadata import TaskMetadata


class STS15STS(AbsTaskSTS):
    metadata = TaskMetadata(
        name="STS15",
        dataset={
            "path": "mteb/sts15-sts",
            "revision": "ae752c7c21bf194d8b67fd573edf7ae58183cbe3",
        },
        description="SemEval STS 2015 dataset",
        reference="https://aclanthology.org/S15-2045",
        type="STS",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="cosine_spearman",
        date=("2008-01-01", "2014-07-28"),
        domains=["Blog", "News", "Web", "Written", "Spoken"],
        task_subtypes=[],
        license="not specified",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{agirre_semeval-2015_2015,
  address = {Denver, Colorado},
  author = {Agirre, Eneko  and
Banea, Carmen  and
Cardie, Claire  and
Cer, Daniel  and
Diab, Mona  and
Gonzalez-Agirre, Aitor  and
Guo, Weiwei  and
Lopez-Gazpio, I{\~n}igo  and
Maritxalar, Montse  and
Mihalcea, Rada  and
Rigau, German  and
Uria, Larraitz  and
Wiebe, Janyce},
  booktitle = {Proceedings of the 9th {I}nternational {W}orkshop on {S}emantic {E}valuation ({S}em{E}val 2015)},
  doi = {10.18653/v1/S15-2045},
  editor = {Nakov, Preslav  and
Zesch, Torsten  and
Cer, Daniel  and
Jurgens, David},
  month = jun,
  pages = {252--263},
  publisher = {Association for Computational Linguistics},
  title = {{S}em{E}val-2015 Task 2: Semantic Textual Similarity, {E}nglish, {S}panish and Pilot on Interpretability},
  url = {https://aclanthology.org/S15-2045/},
  year = {2015},
}
""",
    )

    min_score = 0
    max_score = 5
