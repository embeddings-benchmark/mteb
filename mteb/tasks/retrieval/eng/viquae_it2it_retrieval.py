from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ViQuAEIT2ITRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ViQuAEIT2ITRetrieval",
        description=(
            "ViQuAE is a knowledge-based visual question answering dataset about "
            "named entities. Each query is a photo of an entity (a person, place, "
            "organization, object, ...) with a question in which the entity is "
            "replaced by a reference such as 'this singer', so the entity has to be "
            "recognized from the photo. The corpus holds 100-word Wikipedia passages, "
            "each with the main image of its article. Relevant passages are the "
            "passages of the entity's article that contain the answer, taken from "
            "the official qrels of the authors. The corpus is a subset of the "
            "11.9M passages of the knowledge base chosen without sampling: every "
            "passage of every entity article, and every passage that the authors' "
            "DPR+CLIP test run retrieves for a query (top 100), except passages of "
            "other articles that contain an answer according to the official qrels."
        ),
        reference="https://doi.org/10.1145/3477495.3531753",
        dataset={
            "path": "omkar334/ViQuAEIT2ITRetrieval_133k",
            "revision": "9f86eb2f8fec8d3f8bf1a8c83a1187e7e9af0813",
        },
        type="Any2AnyRetrieval",
        category="it2it",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2021-07-01", "2022-07-06"),
        domains=["Encyclopaedic"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-sa-3.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["image", "text"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{lerner_viquae_2022,
  author = {Lerner, Paul and Ferret, Olivier and Guinaudeau, Camille and Le Borgne, Herv{\'e} and Besan{\c{c}}on, Romaric and Moreno, Jose G. and Lov{\'o}n Melgarejo, Jes{\'u}s},
  booktitle = {Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  doi = {10.1145/3477495.3531753},
  pages = {3108--3120},
  title = {{ViQuAE}, a Dataset for Knowledge-based Visual Question Answering about Named Entities},
  year = {2022},
}
""",
        prompt={
            "query": "Find a Wikipedia passage that answers my question about the entity in this image."
        },
    )
