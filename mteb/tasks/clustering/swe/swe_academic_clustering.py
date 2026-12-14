from __future__ import annotations

from mteb.abstasks.clustering import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class SweAcademicClustering(AbsTaskClustering):
    metadata = TaskMetadata(
        name="SweAcademicClustering",
        description=(
            "Clustering of 2024-2026 openly licensed (CC-BY/CC0/CC-BY-SA) Swedish academic "
            "publications into 7 balanced scientific disciplines across two subsets: "
            "title-only (s2s) and title+abstract (p2p). Labels are dual-verified by "
            "OpenAlex (primary_topic.score >= 0.70) and an independent LLM audit."
        ),
        reference="https://huggingface.co/datasets/naiss-se/swe-academic-clustering",
        dataset={
            "path": "naiss-se/swe-academic-clustering",
            "revision": "1408a262b508925ba9844452b6e0cc4ce300605f",
        },
        type="Clustering",
        category="t2c",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs={"s2s": ["swe-Latn"], "p2p": ["swe-Latn"]},
        main_score="v_measure",
        date=("2024-01-01", "2026-12-31"),
        domains=["Academic", "Written"],
        task_subtypes=["Thematic clustering"],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        prompt="Identify the scientific field of the Swedish academic text",
        bibtex_citation=r"""
@misc{moell_swe_academic_clustering_2026,
  author = {Mo{\"e}ll, Birger},
  title = {SweAcademicClustering: Open-Licensed Dual-Verified Swedish Academic Clustering Benchmark},
  year = {2026},
  publisher = {Hugging Face},
  url = {https://huggingface.co/datasets/naiss-se/swe-academic-clustering},
}
""",
    )
