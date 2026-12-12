from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class RELEVER(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="RELEVER",
        description=(
            "RELEVER (Relation Evidence Retrieval): retrieve English Wikipedia paragraphs that assert "
            "a given relation between an instance of an entity type and an anchor entity, e.g. "
            "universities that participate in the Fulbright Program. Paragraphs that mention the right "
            "entities with a different relation, or the same relation with other entities, are not "
            "relevant. Queries were written by GPT-5.4; a human study rated 200 of them for realism. "
            "Relevance labels come from a GPT-5.2 judge validated against human labels (96% agreement, "
            "kappa 0.91), pooled over the top 500 of 18 retrievers. All queries search one shared corpus "
            "of 1,080,071 paragraphs. The 1,029 of 1,100 queries with at least one relevant paragraph "
            "are evaluated, as in the paper. Unjudged paragraphs count as non-relevant, so nDCG@10 is "
            "reliable for new systems but deep recall is a lower bound."
        ),
        reference="https://arxiv.org/abs/XXXX.XXXXX",
        dataset={
            "path": "deer2222/RELEVER",
            "revision": "65394167a0ffa4eb82b9f176f4462e69f8e979ab",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2001-01-15", "2026-07-08"),
        domains=["Encyclopaedic", "Written"],
        task_subtypes=[],
        license="cc-by-sa-4.0",
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="LM-generated and verified",
        bibtex_citation=r"""
@misc{stolov_similar_2026,
  archiveprefix = {arXiv},
  author = {Eyal Stolov and Yoav Goldberg and Oren Glickman},
  eprint = {XXXX.XXXXX},
  primaryclass = {cs.CL},
  title = {Similar but Not Asserted: RELEVER, a Benchmark for Relation Evidence Retrieval},
  url = {https://arxiv.org/abs/XXXX.XXXXX},
  year = {2026},
}
""",
        prompt={
            "query": "Given a statement of a relation between entities, retrieve Wikipedia paragraphs that assert this relation"
        },
    )
