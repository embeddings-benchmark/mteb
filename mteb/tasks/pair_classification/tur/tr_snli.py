from mteb.abstasks.pair_classification import AbsTaskPairClassification
from mteb.abstasks.task_metadata import TaskMetadata


class TRSNLI(AbsTaskPairClassification):
    input1_column_name = "sent1"
    input2_column_name = "sent2"

    metadata = TaskMetadata(
        name="TRSNLI",
        dataset={
            "path": "trmteb/snli_tr",
            "revision": "1a7c8c8690c8fbd5e4e3ac4cd475643bfeb2824c",
        },
        description="Turkish natural language inference (SNLI-TR, the machine-translated SNLI of NLI-TR) as pair "
        "classification: given a premise and a hypothesis, decide whether the premise entails the hypothesis. "
        "Entailment is the positive class; neutral, contradiction and the 176 test pairs without a gold label "
        "(no annotator majority, '-' in SNLI) count as not entailed.",
        reference="https://aclanthology.org/2020.emnlp-main.662/",
        type="PairClassification",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["tur-Latn"],
        main_score="max_ap",
        date=("2015-01-01", "2020-12-31"),
        domains=["Non-fiction", "Written"],
        task_subtypes=[],
        license="cc-by-sa-4.0",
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
