from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class CommonsSpeciesI2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CommonsSpeciesI2VARetrieval",
        description=(
            "Species retrieval from Wikimedia Commons. The query is a photograph of a "
            "species and the relevant documents are field videos of the same species, "
            "with their natural soundtrack. Species are linked to the files by Wikidata, "
            "and a photo and its videos are always by different authors."
        ),
        reference="https://huggingface.co/datasets/mteb/CommonsSpeciesI2VARetrieval",
        dataset={
            "path": "mteb/CommonsSpeciesI2VARetrieval",
            "revision": "956d26be020c095e8bd5356a3e5b7c0d8e4c1bb7",
        },
        type="Any2AnyRetrieval",
        category="i2va",
        modalities=["image", "video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("1992-01-01", "2026-12-06"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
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
            "species with its natural soundtrack and the relevant documents are "
            "photographs of the same species. Species are linked to the files by "
            "Wikidata, and a video and its photos are always by different authors."
        ),
        reference="https://huggingface.co/datasets/mteb/CommonsSpeciesVA2IRetrieval",
        dataset={
            "path": "mteb/CommonsSpeciesVA2IRetrieval",
            "revision": "936261324c35b95d817a475986be76124bfa3af6",
        },
        type="Any2AnyRetrieval",
        category="va2i",
        modalities=["video", "audio", "image"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("1983-04-01", "2026-12-06"),
        domains=["Nature", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Retrieve photographs that show the same species as the video."
        },
    )
