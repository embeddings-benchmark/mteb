from __future__ import annotations

from mteb.abstasks import AbsTaskPairClassification
from mteb.abstasks.task_metadata import TaskMetadata


class FINDsumPairClassification(AbsTaskPairClassification):
    metadata = TaskMetadata(
        name="FINDsumPairClassification",
        dataset={
            "path": "9mark9/FINDsum",
            "revision": "df6d61e691f970045b9112292ff8ce8effcbf9bf",
        },
        description=(
            "Pair classification on US 10-K annual reports from the FINDSum "
            "(Liquidity) dataset: each report body is paired with its own "
            "'liquidity and capital resources' section (label 1) and with the "
            "section of a different sampled report (label 0); the task is to tell "
            "a report's own liquidity section from another's. The liquidity "
            "section is FINDSum's reference summary and is excluded from the "
            "report text, which is lowercased and tokenized as released upstream "
            "and keeps its placeholders (`replace_table_token_<i>_th`, "
            "`story_separator_special_tag`). Built from 998 documents of the "
            "FINDSum test split (1996 pairs). Documents average about 11.7k "
            "characters, so models limited to 512 tokens only see the start."
        ),
        reference="https://aclanthology.org/2022.findings-emnlp.145/",
        type="PairClassification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="max_ap",
        date=("2011-01-01", "2021-12-31"),
        domains=["Financial", "Written"],
        task_subtypes=[],
        license="odc-by",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{liu-etal-2022-long,
  address = {Abu Dhabi, United Arab Emirates},
  author = {Liu, Shuaiqi and Cao, Jiannong and Yang, Ruosong and Wen, Zhiyuan},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2022},
  pages = {1995--2010},
  publisher = {Association for Computational Linguistics},
  title = {Long Text and Multi-Table Summarization: Dataset and Method},
  url = {https://aclanthology.org/2022.findings-emnlp.145},
  year = {2022},
}
""",
    )

    label_column_name: str = "score"
