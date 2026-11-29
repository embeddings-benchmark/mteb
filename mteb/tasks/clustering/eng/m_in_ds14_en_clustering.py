from mteb.abstasks.clustering import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class MInDS14EnClustering(AbsTaskClustering):
    max_fraction_of_documents_to_embed = None
    metadata = TaskMetadata(
        name="MInDS14EnClustering",
        description="Clustering of English e-banking customer requests from MInDS-14 by their 14 intents. "
        "The texts are the released speech recognition transcriptions of the en-US, en-GB and en-AU recordings, "
        "deduplicated across the three locales. "
        "Reconstructs the FinMTEB MInDS14EnClustering task from its upstream source; scores are not directly comparable to FinMTEB's.",
        reference="https://huggingface.co/datasets/PolyAI/minds14",
        dataset={
            "path": "9mark9/MInDS14EnClustering",
            "revision": "1923ca1b07b4e73591a5f61ac3218c3f5b1f0c8d",
        },
        type="Clustering",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="v_measure",
        date=(
            "2021-04-01",
            "2021-04-30",
        ),  # arXiv preprint date; collection date not stated
        domains=["Financial", "Spoken"],
        task_subtypes=[],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=["en-US", "en-GB", "en-AU"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{DBLP:journals/corr/abs-2104-08524,
  address = {Online and Punta Cana, Dominican Republic},
  author = {Gerz, Daniela and Su, Pei-Hao and Kusztos, Razvan and Mondal, Avishek and Lis, Micha{\l} and Singhal, Eshan and Mrk{\v{s}}i{\'c}, Nikola and Wen, Tsung-Hsien and Vuli{\'c}, Ivan},
  booktitle = {Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/v1/2021.emnlp-main.591},
  editor = {Moens, Marie-Francine and Huang, Xuanjing and Specia, Lucia and Yih, Scott Wen-tau},
  month = {nov},
  pages = {7468--7475},
  publisher = {Association for Computational Linguistics},
  title = {Multilingual and Cross-Lingual Intent Detection from Spoken Data},
  url = {https://aclanthology.org/2021.emnlp-main.591/},
  year = {2021},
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
        adapted_from=["MInDS14"],
        prompt="Identify the intent of the given e-banking customer request",
    )
