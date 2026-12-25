from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class CommonsSpeciesI2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesI2VRetrieval",
        description=(
            "Species retrieval from Wikimedia Commons. The query is a photograph of a "
            "species and the relevant documents are field videos of the same species. "
            "Species are linked to the files by Wikidata, and a photo and its videos are "
            "always by different authors."
        ),
        reference="https://huggingface.co/datasets/mteb/CommonsSpeciesI2VRetrieval",
        dataset={
            "path": "mteb/CommonsSpeciesI2VRetrieval",
            "revision": "129a5f5aef2962700cbd7ac0c8828bbd45b1e821",
        },
        type="Any2AnyRetrieval",
        category="i2v",
        modalities=["image", "video"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("1983-04-01", "2026-11-18"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file, from its Commons page (both tasks, 1000 unique files): CC BY-SA 674, CC BY 240,
        # public domain 57, CC0 29; listed per item in attribution.csv on the Hub
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Retrieve videos that show the same species as the photograph."
        },
    )


class CommonsSpeciesV2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesV2IRetrieval",
        description=(
            "Species retrieval from Wikimedia Commons. The query is a field video of a "
            "species and the relevant documents are photographs of the same species. "
            "Species are linked to the files by Wikidata, and a video and its photos are "
            "always by different authors."
        ),
        reference="https://huggingface.co/datasets/mteb/CommonsSpeciesV2IRetrieval",
        dataset={
            "path": "mteb/CommonsSpeciesV2IRetrieval",
            "revision": "66e4db585eb36e1eae9b83bffa78556695a84ea6",
        },
        type="Any2AnyRetrieval",
        category="v2i",
        modalities=["video", "image"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("1983-04-01", "2026-11-18"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        # per file, from its Commons page (both tasks, 1000 unique files): CC BY-SA 674, CC BY 240,
        # public domain 57, CC0 29; listed per item in attribution.csv on the Hub
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Retrieve photographs that show the same species as the video."
        },
    )
