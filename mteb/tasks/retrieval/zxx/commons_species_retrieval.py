from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class CommonsSpeciesI2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesI2VARetrieval",
        description=(
            "Species retrieval from Wikimedia Commons. The query is a photograph of a "
            "species and the relevant documents are field videos of the same species, "
            "with their original soundtrack. Species are linked to the files by Wikidata, "
            "and a photo and its videos are always by different authors."
        ),
        reference="https://huggingface.co/datasets/mteb/CommonsSpeciesI2VARetrieval",
        dataset={
            "path": "mteb/CommonsSpeciesI2VARetrieval",
            "revision": "b91bdd280a9e09c73dba1010759ef02e96bfcc61",
        },
        type="Any2AnyRetrieval",
        category="i2va",
        modalities=["image", "video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("1992-01-01", "2026-11-18"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file, from its Commons page (both tasks, 739 unique files): CC BY-SA 499, CC BY 179,
        # public domain 43, CC0 18; listed per item in attribution.csv on the Hub
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Retrieve videos with sound that show the same species as the photograph."
        },
    )


class CommonsSpeciesVA2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesVA2IRetrieval",
        description=(
            "Species retrieval from Wikimedia Commons. The query is a field video of a "
            "species with its original soundtrack and the relevant documents are "
            "photographs of the same species. Species are linked to the files by "
            "Wikidata, and a video and its photos are always by different authors."
        ),
        reference="https://huggingface.co/datasets/mteb/CommonsSpeciesVA2IRetrieval",
        dataset={
            "path": "mteb/CommonsSpeciesVA2IRetrieval",
            "revision": "9ce65a7704fb06687565c06e9f2a53a40f2fa691",
        },
        type="Any2AnyRetrieval",
        category="va2i",
        modalities=["video", "audio", "image"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("1983-04-01", "2026-11-18"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file, from its Commons page (both tasks, 739 unique files): CC BY-SA 499, CC BY 179,
        # public domain 43, CC0 18; listed per item in attribution.csv on the Hub
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Retrieve photographs that show the same species as the video."
        },
    )
