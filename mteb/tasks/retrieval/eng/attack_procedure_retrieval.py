from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ATTACKProcedureRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ATTACKProcedureRetrieval",
        description=(
            "Given one or two sentences on what a threat group, campaign or piece of software did, retrieve the "
            "MITRE ATT&CK technique it is an example of. The corpus is every active technique and sub-technique of "
            "ATT&CK Enterprise 20.2. The queries are the procedure examples ATT&CK added in 2026, and the relevant "
            "document is the technique MITRE filed the example under. A parent technique is not relevant to an "
            "example filed under its sub-technique."
        ),
        reference="https://attack.mitre.org/",
        dataset={
            "path": "Nootron/ATTACKProcedureRetrieval",
            "revision": "a5eb4942739a47f6b89061676de6aa55b4bae7b2",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2017-05-31", "2026-12-23"),
        domains=["Engineering", "Written"],
        task_subtypes=[],
        license="https://attack.mitre.org/resources/legal-and-branding/terms-of-use/",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@techreport{strom_attack_2020,
  author = {Strom, Blake E. and Applebaum, Andy and Miller, Doug P. and Nickels, Kathryn C. and Pennington, Adam G. and Thomas, Cody B.},
  institution = {The MITRE Corporation},
  number = {MP180360R1},
  title = {{MITRE ATT\&CK}: Design and Philosophy},
  url = {https://attack.mitre.org/docs/ATTACK_Design_and_Philosophy_March_2020.pdf},
  year = {2020},
}
""",
        prompt={
            "query": "Given a description of attacker behavior, retrieve the MITRE ATT&CK technique it is an example of"
        },
    )
