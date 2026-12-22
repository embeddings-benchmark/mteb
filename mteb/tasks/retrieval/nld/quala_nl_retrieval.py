from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class QuALANLRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="QuALANLRetrieval",
        description="Given a question a citizen might ask at the municipal counter, retrieve the passages of Dutch "
        "law that answer it. The questions were written by the authors of QuALA-NL and linked by experts to passages "
        "of three laws: the Algemene Ouderdomswet (old age pensions), the Participatiewet (social assistance) and the "
        "Vreemdelingenwet 2000 (immigration). Articles longer than 150 words are split into several passages.",
        reference="https://aclanthology.org/2026.lrec-1.49/",
        dataset={
            "path": "clips-hub/mteb-nl-quala",
            "revision": "296cf9d92cbd1d15389b840f73366ef9f62115db",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["nld-Latn"],
        main_score="ndcg_at_10",
        # versions of the laws cited in the paper, it does not state when the questions were written
        date=("2024-01-01", "2025-01-01"),
        domains=["Legal", "Written"],
        task_subtypes=["Article retrieval"],
        license="apache-2.0",
        annotations_creators="expert-annotated",
        dialect=["nl-NL"],
        # passages: found (official law texts), questions: created by the authors
        sample_creation="multiple",
        bibtex_citation=r"""
@inproceedings{vandrie_quala-nl_2026,
  title = {{Q}u{ALA}-{NL}: Question {\&} Answer with Legal Attribution in {D}utch},
  author = {van Drie, Romy A.N.  and
      Bakker, Roos M.  and
      Di Scala, Daan L.  and
      de Boer, Maaike},
  editor = {Piperidis, Stelios  and
      Bel, N{\'u}ria  and
      van den Heuvel, Henk  and
      Ide, Nancy  and
      Krek, Simon  and
      Toral, Antonio},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference},
  month = may,
  year = {2026},
  address = {Palma de Mallorca, Spain},
  publisher = {ELRA Language Resource Association},
  url = {https://aclanthology.org/2026.lrec-1.49/},
  doi = {10.63317/5i9bqybga69e},
  pages = {674--684},
}
""",
        prompt={
            "query": "Gegeven een juridische vraag, haal documenten op die kunnen helpen bij het beantwoorden van de vraag"
        },
    )
