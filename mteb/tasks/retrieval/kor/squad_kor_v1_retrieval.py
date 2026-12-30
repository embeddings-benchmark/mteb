from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SQuADKorV1Retrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SQuADKorV1Retrieval",
        description="Retrieval version of KorQuAD 1.0, a Korean machine reading comprehension dataset whose questions were written by crowdworkers on Korean Wikipedia articles, following the SQuAD v1.0 format (it is not a translation of SQuAD).",
        reference="https://huggingface.co/datasets/yjoonjang/squad_kor_v1",
        dataset={
            "path": "yjoonjang/squad_kor_v1",
            "revision": "2b4ee1f3b143a04792da93a3df21933c5fe9eed3",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["kor-Hang"],
        main_score="ndcg_at_10",
        date=("2018-01-01", "2019-12-31"),
        domains=["Encyclopaedic", "Written"],
        task_subtypes=["Question answering"],
        license="cc-by-nd-4.0",  # KorQuAD 1.0 card; the KorQuAD site gives CC BY-ND 2.0 KR
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{lim_korquad10_2019,
  title = {KorQuAD1.0: Korean QA Dataset for Machine Reading Comprehension},
  author = {Seungyoung Lim and Myungji Kim and Jooyoul Lee},
  year = {2019},
  eprint = {1909.07005},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/1909.07005},
}
""",
    )
