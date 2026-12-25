from mteb.abstasks.pair_classification import AbsTaskPairClassification
from mteb.abstasks.task_metadata import TaskMetadata


class UAEPlaceNamesPC(AbsTaskPairClassification):
    metadata = TaskMetadata(
        name="UAEPlaceNamesPC",
        description=(
            "Do an Arabic spelling and a Latin-script spelling name the same place in the United Arab Emirates? "
            "Positive pairs are two spellings of one place taken from official registers. Each has up to two hard "
            "negatives: the same Arabic spelling with the official English name of the most similar other place, and "
            "the same English spelling with the official Arabic name of the most similar other place (for example "
            "the Arabic of Al Barsha South Fifth against Al Barsha South Fourth)."
        ),
        dataset={
            "path": "taza-ae/uae-place-names-bench",
            "revision": "a3a528274f2c2090937e750156eaa700de44ee94",
            "name": "pairs",
        },
        reference="https://github.com/taza-ae/uae-place-names-bench",
        type="PairClassification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["ara-Arab", "eng-Latn"],
        main_score="max_ap",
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
