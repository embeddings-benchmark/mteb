from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_CITATION = r"""
@inproceedings{chen_can_2023,
  author = {Chen, Yang and Hu, Hexiang and Luan, Yi and Sun, Haitian and Changpinyo, Soravit and Ritter, Alan and Chang, Ming-Wei},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  pages = {14948--14968},
  title = {Can Pre-trained Vision and Language Models Answer Visual Information-Seeking Questions?},
  year = {2023},
}
"""


class InfoSeekIT2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="InfoSeekIT2TRetrieval",
        description="Retrieve source information to answer questions about images.",
        reference="https://aclanthology.org/2023.emnlp-main.925",
        dataset={
            "path": "mteb/mbeir_infoseek_task6",
            "revision": "4510aa3b456b23f39564694e053e70492cc1de9f",
        },
        type="Any2AnyRetrieval",
        category="it2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2023-01-01", "2023-12-31"),
        domains=["Encyclopaedic"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="found",
        bibtex_citation=_CITATION,
        prompt={
            "query": "Find a paragraph from Wikipedia that answers my question about this image."
        },
    )


class InfoSeekMiniIT2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="InfoSeekMiniIT2TRetrieval",
        description=(
            "Retrieve a Wikipedia passage that answers a question about an image. The subset has "
            "1,408 queries without the taxonomy questions. Its 14,325 documents are all passages of the "
            "1,038 Wikipedia articles that answer a question of the full task, plus 581 passages of 405 "
            "other articles whose title starts with 'St.'."
        ),
        reference="https://aclanthology.org/2023.emnlp-main.925",
        dataset={
            "path": "mteb/InfoSeekMiniIT2T",
            "revision": "e876f52ea0cf3530b8e9aedceeedf5a872a04d0e",
        },
        type="Any2AnyRetrieval",
        category="it2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2023-01-01", "2023-12-31"),
        domains=["Encyclopaedic"],
        task_subtypes=["Image Text Retrieval"],
        license="not specified",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="found",
        bibtex_citation=_CITATION,
        prompt={
            "query": "Find a paragraph from Wikipedia that answers my question about this image."
        },
        adapted_from=["InfoSeekIT2TRetrieval"],
    )
