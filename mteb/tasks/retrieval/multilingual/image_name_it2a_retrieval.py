from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ImageNameIT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ImageNameIT2ARetrieval",
        description=(
            "Find the recording of a word from a picture and a language. The query is a photo of a common thing, such "
            "as an apple or a hammer, and a question such as 'How do you say this in French?'. The documents are "
            "recordings of single words in several languages from Wikimedia Commons, including the same word in the "
            "other languages."
        ),
        reference="https://www.wikidata.org/wiki/Property:P443",
        dataset={
            "path": "mteb/ImageNameIT2ARetrieval",
            "revision": "0d7fcf4e41546448795cfab5546f9ce91a65523b",
        },
        type="Any2AnyRetrieval",
        category="it2a",
        modalities=["audio", "image", "text"],
        eval_splits=["test"],
        # English requests; the other languages are spoken in the recordings
        eval_langs=[
            "eng-Latn",
            "ara-Arab",
            "ces-Latn",
            "deu-Latn",
            "fra-Latn",
            "nld-Latn",
            "pol-Latn",
            "rus-Cyrl",
            "swe-Latn",
            "tam-Taml",
            "ukr-Cyrl",
        ],
        main_score="ndcg_at_10",
        # first and last upload of the used files on Wikimedia Commons; names read from Wikidata on the last day
        date=("2004-10-10", "2027-01-02"),
        domains=["Encyclopaedic", "Spoken"],
        task_subtypes=["Speech Retrieval"],
        # CC BY, CC BY-SA, CC0 or public domain, per file in attribution.csv
        license="multiple",
        # from the Wikidata statements and labels
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@article{vrandecic_wikidata_2014,
  author = {Vrandečić, Denny and Krötzsch, Markus},
  doi = {10.1145/2629489},
  issn = {1557-7317},
  journal = {Communications of the ACM},
  month = sep,
  number = {10},
  pages = {78–85},
  publisher = {Association for Computing Machinery (ACM)},
  subtitle = {a free collaborative knowledgebase},
  title = {Wikidata},
  url = {http://dx.doi.org/10.1145/2629489},
  volume = {57},
  year = {2014},
}
""",
        prompt={
            "query": "Given a picture of a thing and a language, retrieve the recording of its name in that language."
        },
    )
