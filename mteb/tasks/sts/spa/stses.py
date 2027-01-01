from mteb.abstasks.sts import AbsTaskSTS
from mteb.abstasks.task_metadata import TaskMetadata

_EVAL_SPLIT = "test"


class STSES(AbsTaskSTS):
    metadata = TaskMetadata(
        name="STSES",
        dataset={
            "path": "mteb/STSES",
            "revision": "fe7158e70012087b5a692ce175226a0d213936ad",
        },
        description="Spanish test sets from SemEval-2014 (Agirre et al., 2014) and SemEval-2015 (Agirre et al., 2015)",
        reference="https://huggingface.co/datasets/PlanTL-GOB-ES/sts-es",
        type="STS",
        category="t2t",
        modalities=["text"],
        eval_splits=[_EVAL_SPLIT],
        eval_langs=["spa-Latn"],
        main_score="cosine_spearman",
        date=("2014-01-01", "2015-12-31"),
        domains=["News", "Web", "Written"],
        task_subtypes=["Textual Entailment"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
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
