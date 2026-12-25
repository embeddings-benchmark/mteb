from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_EVAL_LANGS = {
    "ara-eng": ["ara-Arab", "eng-Latn"],
    "eng-ara": ["eng-Latn", "ara-Arab"],
}


class UAEPlaceNamesRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="UAEPlaceNamesRetrieval",
        description=(
            "Cross-script retrieval of official place names in the United Arab Emirates. A query is one spelling of a "
            "place as an official register writes it, in Arabic (ara-eng) or in Latin script (eng-ara); the corpus "
            "holds the official names of all places in the other script. The places are the areas of the Dubai Land "
            "Department list, the districts of Ajman and the emirates and other places of the PCGN toponymic "
            "factfile. More than half of the places have a sibling that differs only by an ordinal, a number or a "
            "direction (Al Barsha First, Al Barsha Second), so the task tests transliteration and the reading of "
            "ordinals across scripts, not topic."
        ),
        dataset={
            "path": "taza-ae/uae-place-names-bench",
            "revision": "a3a528274f2c2090937e750156eaa700de44ee94",
        },
        reference="https://github.com/taza-ae/uae-place-names-bench",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=_EVAL_LANGS,
        main_score="ndcg_at_10",
        date=("2023-09-01", "2026-12-23"),
        domains=["Government", "Written"],
        task_subtypes=[],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{taza_uae-place-names-bench_2026,
  author = {{Taza}},
  howpublished = {\url{https://github.com/taza-ae/uae-place-names-bench}},
  title = {uae-place-names-bench: official place names of the United Arab Emirates in Arabic and English},
  year = {2026},
}
""",
    )
