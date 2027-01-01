from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_LANGUAGES = {
    "fin": ["fin-Latn"],
    "swe": ["swe-Latn"],
}


class FinnishSwedishLongDocRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FinnishSwedishLongDocRetrieval",
        description="Finnish Swedish Long Doc Retrieval (FSLDR) is created by sampling lengthy Finnish and Swedish texts from HPLT v3, selecting high-quality texts, and then using Qwen/Qwen3.5-122B-A10B-GPTQ-Int4 to generate questions based on the texts' paragraphs. We annotated the generated questions and selected only meaningful questions. A dataset item consists of query text pair and associated corpus.",
        reference="https://doi.org/10.3384/nejlt.2000-1533.2026.6770",
        dataset={
            "path": "TurkuNLP/FSLDR",
            "revision": "2f3452d19938a3143df909d6766bf3207b02d77e",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["dev", "test"],
        eval_langs=_LANGUAGES,
        main_score="ndcg_at_10",
        date=(
            "2011-03-18",
            "2024-12-15",
        ),
        domains=[
            "Web",
        ],  # HPLT v3
        task_subtypes=[],
        license="cc0-1.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@article{reunamo_pretraining_2026,
  author = {Akseli Reunamo and Laura-Maria Peltonen and Hans Moen and Sampo Pyysalo},
  doi = {10.3384/nejlt.2000-1533.2026.6770},
  issn = {2000-1533},
  issue = {1},
  journal = {Northern European Journal of Language Technology},
  month = {12},
  title = {Pretraining Finnish ModernBERTs},
  volume = {12},
  year = {2026},
}
""",
    )
