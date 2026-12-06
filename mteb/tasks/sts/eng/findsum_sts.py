from mteb.abstasks.sts import AbsTaskSTS
from mteb.abstasks.task_metadata import TaskMetadata


class FINDsumSTS(AbsTaskSTS):
    metadata = TaskMetadata(
        name="FINDsum",
        dataset={
            "path": "9mark9/FINDsum",
            "revision": "df6d61e691f970045b9112292ff8ce8effcbf9bf",
        },
        description=(
            "Binary document-to-section matching on US 10-K annual reports from "
            "FINDSum-Liquidity, framed as STS as FinMTEB scores it: each report body is "
            "paired with its own 'liquidity and capital resources' section (score 1) and "
            "with the section of a different sampled report (score 0). The liquidity "
            "section is FINDSum's reference summary and is excluded from the report text, "
            "which is lowercased and tokenized as released upstream and keeps its "
            "placeholders (`replace_table_token_<i>_th`, `story_separator_special_tag`). "
            "Adapted from the FINDsum summarization task of FinMTEB but built from 998 "
            "documents of the upstream test split, so scores are not directly comparable "
            "to FinMTEB's. Documents average about 11.7k characters, so models limited to "
            "512 tokens only see the start."
        ),
        reference="https://aclanthology.org/2022.findings-emnlp.145/",
        type="STS",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="cosine_spearman",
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

@inproceedings{tang2025finmteb,
  address = {Suzhou, China},
  author = {Tang, Yixuan and Yang, Yi},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/v1/2025.emnlp-main.179},
  editor = {Christodoulopoulos, Christos and Chakraborty, Tanmoy and Rose, Carolyn and Peng, Violet},
  isbn = {979-8-89176-332-6},
  month = {nov},
  pages = {3620--3638},
  publisher = {Association for Computational Linguistics},
  title = {{F}in{MTEB}: Finance Massive Text Embedding Benchmark},
  url = {https://aclanthology.org/2025.emnlp-main.179/},
  year = {2025},
}
""",
    )

    min_score = 0
    max_score = 1
