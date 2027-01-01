from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class MMEditAT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MMEditAT2ARetrieval",
        description=(
            "Composed audio retrieval derived from the MMEdit test set. Each query "
            "combines an unedited source recording with a natural-language editing "
            "instruction, and the goal is to retrieve the corresponding edited "
            "recording from a global corpus of 3,317 candidates. Byte-identical "
            "target recordings are all marked relevant. Because edited recordings "
            "usually preserve most of their source audio, source-only matching is a "
            "strong shortcut on this task; results should therefore be interpreted "
            "together with an audio-only diagnostic."
        ),
        reference="https://doi.org/10.1109/icme66108.2026.11791988",
        dataset={
            "path": "pranitchawla/MMEdit-AT2A",
            "revision": "ab1ce44e7fc3dc31292c025b6e002915538d4feb",
        },
        type="Any2AnyRetrieval",
        category="at2a",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2019-01-01", "2025-12-23"),
        domains=["AudioScene"],
        task_subtypes=["Environment Sound Retrieval"],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{tao_mmedit_2025,
  author = {Tao, Ye and Wu, Wen and Zhang, Chao and Wu, Mengyue and Wang, Shuai and Xu, Xuenan},
  booktitle = {2026 IEEE International Conference on Multimedia and Expo (ICME)},
  doi = {10.1109/icme66108.2026.11791988},
  month = {July},
  pages = {1–6},
  publisher = {IEEE},
  title = {MMEDIT: A Unified Framework for Multi-Type Audio Editing via Audio Language Model},
  url = {https://doi.org/10.1109/icme66108.2026.11791988},
  year = {2026},
}
""",
        prompt={
            "query": "Given the source audio and an editing instruction, retrieve the corresponding edited audio."
        },
        is_beta=True,
    )
