from mteb.abstasks.sts import AbsTaskSTS
from mteb.abstasks.task_metadata import TaskMetadata


class TRSTSBenchmark(AbsTaskSTS):
    metadata = TaskMetadata(
        name="TRSTSBenchmark",
        dataset={
            "path": "trmteb/stsb-tr",
            "revision": "54cdcafd6ce31ca4d669014b64ebf2174e3e8cd4",
        },
        description="STSb-TR, the Google Cloud Translation of the English STS benchmark into Turkish without human "
        "correction: score the semantic similarity of two sentences on a 0-5 scale.",
        reference="https://github.com/verimsu/STSb-TR",
        type="STS",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="cosine_spearman",
        date=("2012-01-01", "2021-12-31"),
        domains=["News", "Social", "Web", "Written"],
        task_subtypes=[],
        license="cc-by-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="machine-translated",
        bibtex_citation=r"""
@inproceedings{bekenfikri_semantic_2021,
  address = {Online},
  author = {Beken Fikri, Figen  and
Oflazer, Kemal  and
Yanikoglu, Berrin},
  booktitle = {Proceedings of the 1st Workshop on Natural Language Generation, Evaluation, and Metrics (GEM 2021)},
  doi = {10.18653/v1/2021.gem-1.3},
  pages = {24--33},
  publisher = {Association for Computational Linguistics},
  title = {Semantic Similarity Based Evaluation for Abstractive News Summarization},
  year = {2021},
}
""",
        adapted_from=["STSBenchmark"],
    )

    min_score = 0
    max_score = 5
