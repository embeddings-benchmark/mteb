from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TQuadRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="TQuadRetrieval",
        dataset={
            "path": "trmteb/tquad",
            "revision": "2121f7b73a72b55e3ce9771b533d42d259d44071",
        },
        description="TQuAD, the Turkish question answering dataset on Turkish and Islamic science history built for "
        "the Teknofest 2018 AI competition, as a retrieval task (TR-MTEB): given a question, retrieve the "
        "paragraph that answers it.",
        reference="https://github.com/TQuad/turkish-nlp-qa-dataset",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2018-01-01", "2018-12-31"),
        domains=["Encyclopaedic", "Non-fiction", "Written"],
        task_subtypes=["Question answering"],
        license="cc-by-nc-nd-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,  # no article describes TQuAD; the GitHub repository is the reference
    )
