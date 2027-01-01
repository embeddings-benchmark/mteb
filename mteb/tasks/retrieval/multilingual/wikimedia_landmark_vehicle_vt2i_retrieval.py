from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class WikimediaLandmarkVehicleVT2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WikimediaLandmarkVehicleVT2IRetrieval",
        description=(
            "Retrieve a certain kind of picture of the building, place or vehicle in a short silent "
            "video, for example its interior, cockpit, floor plan, a night view, an aerial view or a "
            "painting. The query is the video with a short request in one of 15 languages, which does "
            "not name the thing. The corpus holds other pictures of the same thing and the same kinds "
            "of picture of other things."
        ),
        reference="https://commons.wikimedia.org",
        dataset={
            "path": "mteb/WikimediaLandmarkVehicleVT2IRetrieval",
            "revision": "dee59c98404e3d2bd1a9a5886f275e409cf1dc0e",
        },
        type="Any2AnyRetrieval",
        category="vt2i",
        modalities=["video", "text", "image"],
        eval_splits=["test"],
        eval_langs=[
            "ara-Arab",
            "ces-Latn",
            "deu-Latn",
            "eng-Latn",
            "fra-Latn",
            "ita-Latn",
            "jpn-Jpan",
            "nld-Latn",
            "pol-Latn",
            "por-Latn",
            "rus-Cyrl",
            "spa-Latn",
            "swe-Latn",
            "ukr-Cyrl",
            "zho-Hans",
            "zho-Hant",
        ],
        main_score="ndcg_at_10",
        # first upload of a used file to Wikimedia Commons; request texts read from Wikidata on the last day
        date=("2004-12-15", "2026-12-31"),
        domains=["Encyclopaedic"],
        task_subtypes=[],
        # CC BY, CC BY-SA, CC0 or public domain, per file in attribution_videos.csv and attribution_images.csv
        license="multiple",
        annotations_creators="LM-generated",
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
            "query": "Given a video of a building, place or vehicle and a request for a kind of picture, retrieve the picture of that kind for the same building, place or vehicle."
        },
    )
