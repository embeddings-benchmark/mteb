from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class SpokenNameAT2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="SpokenNameAT2IRetrieval",
        description=(
            "Find the picture that is asked for. The query is a recording of a spoken name, mostly of a country, "
            "region or city and sometimes of an animal or plant, with an English request such as 'Show me its flag.'. "
            "The documents are flags, coats of arms, maps and photos from Wikimedia Commons, including the other "
            "pictures of the same place."
        ),
        reference="https://www.wikidata.org/wiki/Property:P443",
        dataset={
            "path": "mteb/SpokenNameAT2IRetrieval",
            "revision": "3869823593fe3fd867b63d599982d531684dd0f5",
        },
        type="Any2AnyRetrieval",
        category="at2i",
        modalities=["audio", "image", "text"],
        eval_splits=["test"],
        # English requests; the other languages are spoken in the recordings
        eval_langs=[
            "eng-Latn",
            "ces-Latn",
            "deu-Latn",
            "fra-Latn",
            "hun-Latn",
            "ita-Latn",
            "nld-Latn",
            "pol-Latn",
            "rus-Cyrl",
            "spa-Latn",
            "swe-Latn",
            "tam-Taml",
            "ukr-Cyrl",
        ],
        main_score="ndcg_at_10",
        # first and last upload of the used files on Wikimedia Commons; names read from Wikidata on the last day
        date=("2004-09-24", "2026-12-30"),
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
            "query": "Given a spoken name and a request, retrieve the requested picture of what is named."
        },
    )
