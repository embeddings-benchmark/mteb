from mteb.abstasks.pair_classification import AbsTaskPairClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TRMultiNLI(AbsTaskPairClassification):
    input1_column_name = "sent1"
    input2_column_name = "sent2"

    metadata = TaskMetadata(
        name="TRMultiNLI",
        dataset={
            "path": "trmteb/multinli_tr",
            "revision": "8b3103afd9ac658d47925b64124054a0d998f709",
        },
        description="Turkish natural language inference (MultiNLI-TR, the machine-translated MultiNLI of NLI-TR) as "
        "pair classification: given a premise and a hypothesis, decide whether the premise entails the hypothesis. "
        "Entailment is the positive class, neutral and contradiction are negatives. The v1.1 data revision drops "
        "the pairs without a gold label (no annotator majority: 185 matched, 168 mismatched), which v1 counted "
        "as negatives. The test_matched and test_mismatched splits are MultiNLI's matched and mismatched "
        "validation sets (9,815 and 9,832 pairs), since the MultiNLI test labels are not public.",
        reference="https://aclanthology.org/2020.emnlp-main.662/",
        type="PairClassification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test_matched", "test_mismatched"],
        eval_langs=["tur-Latn"],
        main_score="max_ap",
        date=("2017-01-01", "2020-12-31"),
        domains=["Fiction", "Government", "Non-fiction", "Spoken", "Written"],
        task_subtypes=[],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="machine-translated",
        bibtex_citation=r"""
@inproceedings{budur_data_2020,
  address = {Online},
  author = {Budur, Emrah  and
{\"O}z{\c{c}}elik, R{\i}za  and
G{\"u}ng{\"o}r, Tunga},
  booktitle = {Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)},
  pages = {8253--8267},
  publisher = {Association for Computational Linguistics},
  title = {Data and Representation for {T}urkish Natural Language Inference},
  year = {2020},
}
""",
        prompt="Given a premise, retrieve a hypothesis that is entailed by the premise",
    )
