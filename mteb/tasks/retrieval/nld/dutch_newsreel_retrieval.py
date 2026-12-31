from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class DutchNewsreelI2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="DutchNewsreelI2VARetrieval",
        description=(
            "Find the newsreel about the subject of a picture. The queries are the pictures that Wikipedia and Wikidata "
            "use for a subject, such as a person, a ship, a bridge, a building or a device. The documents are 30-second "
            "parts of old Dutch cinema newsreels with spoken commentary."
        ),
        dataset={
            "path": "mteb/DutchNewsreelI2VARetrieval",
            "revision": "a60e7fe1c1abf3c64e8e8fa06e62bc810c7cc678",
        },
        category="i2va",
        modalities=["image", "video", "audio"],
        prompt={"query": "Find the newsreel clip about the subject of this picture."},
        reference="https://www.openbeelden.nl/users/beeldengeluid",
        type="Any2AnyRetrieval",
        eval_splits=["test"],
        eval_langs=["nld-Latn"],
        main_score="ndcg_at_10",
        # dates of the oldest and newest film in the corpus, from the archive; the pictures have no common range
        date=("1931-05-16", "1984-01-01"),
        domains=["News", "Encyclopaedic", "Spoken"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file: films CC BY-SA 3.0 NL or public domain; pictures see attribution.csv on the Hub
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
    )
