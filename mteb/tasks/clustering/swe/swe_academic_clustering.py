from __future__ import annotations

from mteb.abstasks.clustering import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class SweAcademicClustering(AbsTaskClustering):
    metadata = TaskMetadata(
        name="SweAcademicClustering",
        description=(
            "Clustering of Swedish academic publications into seven balanced scientific "
            "disciplines (42 works each: Education, Law & Political Science, Medicine & "
            "Health, History & Literature, Economics & Business, Environmental & Ecology, "
            "and Engineering). Evaluates both title-only (s2s) and title-plus-abstract "
            "(p2p) subsets across 294 openly licensed (CC-BY/CC0/CC-BY-SA) 2024-2026 works "
            "labeled directly from OpenAlex primary_topic (score >= 0.70, no LLM filtering)."
        ),
        reference="https://huggingface.co/datasets/naiss-se/swe-academic-clustering",
        dataset={
            "path": "naiss-se/swe-academic-clustering",
            "revision": "fff1f484a07e464cbbf71c3c01019eb059b8a8c5",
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
