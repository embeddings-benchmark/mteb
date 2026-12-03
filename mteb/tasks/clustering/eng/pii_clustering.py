from mteb.abstasks.clustering import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class PiiClustering(AbsTaskClustering):
    max_fraction_of_documents_to_embed = None
    metadata = TaskMetadata(
        name="PiiClustering",
        description="Clustering of synthetic English financial documents containing personally identifiable information (PII) by document type, "
        "for example EDI messages, bank statements and customer support chat logs. "
        "The 2048 documents are a stratified sample over 8 document types from the English train split of the Gretel synthetic PII finance dataset. "
        "Reconstructs the FinMTEB PiiClustering task from its upstream source; scores are not directly comparable to FinMTEB's.",
        reference="https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual",
        dataset={
            "path": "9mark9/PiiClustering",
            "revision": "be6f89e54bd4ec60f7bb18d5003d8c9e708dc990",
        },
        type="Clustering",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="v_measure",
        date=(
            "2024-06-01",
            "2024-06-11",
        ),  # released on HF 2024-06-09, pinned revision 2024-06-11; generation date not stated
        domains=["Financial", "Written"],
        task_subtypes=["Thematic clustering"],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="LM-generated and verified",
        bibtex_citation=r"""
@software{gretel-synthetic-pii-finance-multilingual-2024,
  author = {Watson, Alex and Meyer, Yev and Van Segbroeck, Maarten and Grossman, Matthew and Torbey, Sami and Mlocek, Piotr and Greco, Johnny},
  month = {June},
  title = {{Synthetic-PII-Financial-Documents-North-America}: A synthetic dataset for training language models to label and detect PII in domain specific formats},
  url = {https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual},
  year = {2024},
}

@inproceedings{tang2025finmteb,
  address = {Suzhou, China},
  author = {Tang, Yixuan and Yang, Yi},
  booktitle = {Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/v1/2025.emnlp-main.179},
  editor = {Christodoulopoulos, Christos and Chakraborty, Tanmoy and Rose, Carolyn and Peng, Violet},
  month = {nov},
  pages = {3620--3638},
  publisher = {Association for Computational Linguistics},
  title = {FinMTEB: Finance Massive Text Embedding Benchmark},
  url = {https://aclanthology.org/2025.emnlp-main.179/},
  year = {2025},
}
""",
        prompt="Identify the document type of the given financial document",
    )
