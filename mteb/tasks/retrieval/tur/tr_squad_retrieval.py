from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class TRSQuADRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="TRSQuADRetrieval",
        dataset={
            "path": "trmteb/squad-tr",
            "revision": "3445ec211ddbfaf2cee901fea3c19e14e825d119",
        },
        description="SQuAD-TR, the Amazon Translate translation of SQuAD 2.0 into Turkish, as a retrieval task "
        "(TR-MTEB): given a question, retrieve the Wikipedia paragraph it was written for. 72% of the test "
        "queries (5,945 of 8,291) are SQuAD 2.0 unanswerable questions, whose paragraph is on topic but does not "
        "contain the answer: SQuAD-TR kept all of them and dropped the answerable questions whose answer span it "
        "could not re-align.",
        reference="https://github.com/boun-tabi/SQuAD-TR",
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="ndcg_at_10",
        date=("2016-01-01", "2023-12-31"),
        domains=["Encyclopaedic", "Non-fiction", "Written"],
        task_subtypes=["Question answering"],
        license="cc-by-nc-nd-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="machine-translated",
        bibtex_citation=r"""
@article{budur_building_2024,
  author = {Budur, Emrah and {\"O}z{\c{c}}elik, R{\i}za and Soylu, Dilara and Khattab, Omar and G{\"u}ng{\"o}r, Tunga and Potts, Christopher},
  journal = {arXiv preprint arXiv:2401.03590},
  title = {Building Efficient and Effective OpenQA Systems for Low-Resource Languages},
  year = {2024},
}
""",
    )
