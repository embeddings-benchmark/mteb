from mteb.abstasks.clustering import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class FinanceArxivP2PClustering(AbsTaskClustering):
    metadata = TaskMetadata(
        name="FinanceArxivP2PClustering",
        description=(
            "Clustering of abstracts of arXiv quantitative finance (q-fin) papers by their primary subcategory "
            "(CP, GN, MF, PM, PR, RM, ST, TR). Follows the FinanceArxiv-p2p task of FinMTEB, rebuilt from "
            "arXiv's own CC0 metadata harvested over OAI-PMH: a seeded random sample of 4,096 papers first "
            "submitted between January 2015 and December 2024, the same papers as FinanceArxivS2SClustering."
            " Scores are not directly comparable to those reported in FinMTEB, because the data is a rebuilt sample."
        ),
        reference="https://info.arxiv.org/help/oa/index.html",
        dataset={
            "path": "9mark9/FinanceArxivP2PClustering",
            "revision": "6a6892d31cdf91d518163fceceb2dc4d5dabfcb9",
        },
        type="Clustering",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="v_measure",
        date=("2015-01-01", "2024-12-31"),
        domains=["Academic", "Financial", "Written"],
        task_subtypes=["Thematic clustering"],
        license="cc0-1.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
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
        prompt="Identify the quantitative finance subcategory of arXiv papers based on the abstracts",
    )

    # The dataset is already a 4,096-paper sample, so embed all of it and draw
    # half of it (with replacement) for each of the clustering experiments.
    max_fraction_of_documents_to_embed = None
    max_documents_per_cluster = 2048
