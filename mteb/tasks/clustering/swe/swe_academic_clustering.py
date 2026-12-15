from __future__ import annotations

from mteb.abstasks.clustering import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class SweAcademicClustering(AbsTaskClustering):
    metadata = TaskMetadata(
        name="SweAcademicClustering",
        description=(
            "Clustering of Swedish academic publications into seven scientific disciplines "
            "(Education, Law & Political Science, Medicine & Health, History & Literature, "
            "Economics & Business, Environmental & Ecology, and Engineering). Evaluates both "
            "title-only (s2s) and title-plus-abstract (p2p) subsets across 400 openly licensed "
            "(CC-BY/CC0/CC-BY-SA) 2024-2026 works whose OpenAlex primary-topic labels "
            "(score >= 0.70) agreed with zero-shot classification by google/gemma-4-31B-it."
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
        bibtex_citation=None,
    )
