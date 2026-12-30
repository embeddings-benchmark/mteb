from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ExplainerClipI2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ExplainerClipI2VARetrieval",
        description=(
            "Find the explainer clip about the subject of a picture. The queries are the pictures that Wikipedia and "
            "Wikidata use for a subject, such as an animal, a building, a machine or a natural phenomenon. The "
            "documents are excerpts of up to 30 seconds, with German narration, of clips of the German broadcaster ZDF (series Terra X). "
            "A clip is relevant if a Wikipedia article about the subject embeds it or its title names the subject."
        ),
        dataset={
            "path": "mteb/ExplainerClipI2VARetrieval",
            "revision": "08f66d73008f43065b9e3c3a18eae4b53bce06d4",
        },
        category="i2va",
        modalities=["image", "video", "audio"],
        prompt={
            "query": "Find the narrated video clip about the subject of this picture."
        },
        reference="https://commons.wikimedia.org/wiki/Category:Videos_by_Terra_X",
        type="Any2AnyRetrieval",
        eval_splits=["test"],
        eval_langs=["deu-Latn"],
        main_score="ndcg_at_10",
        # earliest and latest date on the Commons pages of the 349 clips; the pictures have no common range
        date=("2016-12-11", "2026-04-20"),
        domains=["Encyclopaedic", "Web", "Spoken"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file, from its Commons page; listed per item in attribution.csv on the Hub
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
    )


class ExplainerClipVA2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ExplainerClipVA2IRetrieval",
        description=(
            "Find a picture of the subject of an explainer clip. The queries are excerpts of up to 30 seconds, with German "
            "narration, of clips of the German broadcaster ZDF (series Terra X). The documents are the pictures that Wikipedia "
            "and Wikidata use for subjects such as an animal, a building, a machine or a natural phenomenon. A picture "
            "is relevant if a Wikipedia article about its subject embeds the clip or the clip title names the subject."
        ),
        dataset={
            "path": "mteb/ExplainerClipVA2IRetrieval",
            "revision": "2940e0beb8a535f09b17e7b49d644dc453834e51",
        },
        category="va2i",
        modalities=["video", "audio", "image"],
        prompt={
            "query": "Find a picture of the subject that this narrated video clip is about."
        },
        reference="https://commons.wikimedia.org/wiki/Category:Videos_by_Terra_X",
        type="Any2AnyRetrieval",
        eval_splits=["test"],
        eval_langs=["deu-Latn"],
        main_score="ndcg_at_10",
        # earliest and latest date on the Commons pages of the 349 clips; the pictures have no common range
        date=("2016-12-11", "2026-04-20"),
        domains=["Encyclopaedic", "Web", "Spoken"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file, from its Commons page; listed per item in attribution.csv on the Hub
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
    )
