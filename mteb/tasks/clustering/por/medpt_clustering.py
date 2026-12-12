from mteb.abstasks.clustering import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class MedPTClustering(AbsTaskClustering):
    """MedPT medical-specialty clustering. 12 single specialties x 50 questions."""

    metadata = TaskMetadata(
        name="MedPTClustering",
        description=(
            "Cluster Brazilian Portuguese medical questions by the specialty of "
            "the professional who answered them. Uses the 12 most frequent "
            "single specialties in AKCIT/MedPT (e.g., Ginecologista, Ortopedista "
            "- traumatologista, Psiquiatra; answers from professionals listing "
            "several specialties are excluded), with 50 questions sampled per "
            "specialty (600 in total)."
        ),
        reference="https://huggingface.co/datasets/AKCIT/MedPT",
        dataset={
            "path": "MTEB-BR/MedPTClustering",
            "revision": "5c0c9474bf7f63e72c909aad38e4bd65bbb46e16",
        },
        type="Clustering",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["por-Latn"],
        main_score="v_measure",
        date=("2024-01-01", "2024-12-31"),
        domains=["Medical", "Written"],
        task_subtypes=["Topic classification"],
        license="not specified",
        annotations_creators="expert-annotated",
        dialect=["pt-BR"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{farber_medpt_2026,
  title = {{M}ed{PT}: A Massive Medical Question Answering Dataset for {B}razilian-{P}ortuguese Speakers},
  author = {Farber, Fernanda Bufon and Brito, Iago Alves and Dollis, Julia Soares and Ribeiro, Pedro Schindler Freire Brasil and Sousa, Rafael Teixeira and Galv{\~a}o Filho, Arlindo Rodrigues},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference (LREC 2026)},
  month = may,
  year = {2026},
  address = {Palma, Mallorca, Spain},
  publisher = {European Language Resources Association (ELRA)},
  pages = {2419--2429},
  doi = {10.63317/5mrjjtbsf6rv},
  url = {https://arxiv.org/abs/2511.11878},
}
""",
    )

    input_column_name = "sentences"
    label_column_name = "label"
    # the datasets are small (<= ~5k documents): embed all of them instead of the default 4% sample
    max_fraction_of_documents_to_embed = None
