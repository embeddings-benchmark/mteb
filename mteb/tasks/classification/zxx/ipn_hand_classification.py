from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class IPNHandVideoClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="IPNHandVideoClassification",
        description=(
            "Recognize which of 13 hand gestures for a touchless screen a person makes, such as a click, a double "
            "click, a throw to the left or zooming in. Each clip shows one gesture. The people in the test split are "
            "not in the training split."
        ),
        reference="https://gibranbenitez.github.io/IPN_Hand",
        dataset={
            "path": "mteb/IPNHandVideoClassification",
            "revision": "dbac102366afc9080ea9dd9ddcbe5f071801d6a3",
        },
        type="VideoClassification",
        category="v2c",
        modalities=["video"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="accuracy",
        # the recording dates are not published, this is the arXiv submission
        date=("2020-04-20", "2020-04-20"),
        domains=["Activity"],
        task_subtypes=["Activity recognition"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{benitez_ipn_2021,
  author = {Benitez-Garcia, Gibran and Olivares-Mercado, Jesus and Sanchez-Perez, Gabriel and Yanai, Keiji},
  booktitle = {25th International Conference on Pattern Recognition, {ICPR 2020}, Milan, Italy, Jan 10--15, 2021},
  organization = {IEEE},
  pages = {4340--4347},
  title = {IPN Hand: A Video Dataset and Benchmark for Real-Time Continuous Hand Gesture Recognition},
  year = {2021},
}
""",
        prompt="Classify the hand gesture in the video.",
    )
    input_column_name = "video"
    label_column_name: str = "label"
    # all training clips, as in the paper
    samples_per_label = 148
    n_experiments = 1
