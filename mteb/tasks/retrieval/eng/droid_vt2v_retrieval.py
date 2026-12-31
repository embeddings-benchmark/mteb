from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class DROIDVT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="DROIDVT2VRetrieval",
        description=(
            "Find a robot demonstration in the setup shown in a video. The query is a video of a robot arm doing one "
            "task and an instruction for another task. The right document is the video of the robot following that "
            "instruction in the same place, filmed by a second camera."
        ),
        reference="https://droid-dataset.github.io/",
        dataset={
            "path": "mteb/DROIDVT2VRetrieval",
            "revision": "6d6ebada233f0390fea7351f7a31ad13d4045648",
        },
        type="Any2AnyRetrieval",
        category="vt2v",
        modalities=["video", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2023-04-07", "2023-12-04"),
        domains=["Robotics", "Scene"],
        task_subtypes=[],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{khazatsky_droid_2024,
  archiveprefix = {arXiv},
  author = {Alexander Khazatsky and Karl Pertsch and Suraj Nair and Ashwin Balakrishna and Sudeep Dasari and Siddharth Karamcheti and Soroush Nasiriany and Mohan Kumar Srirama and Lawrence Yunliang Chen and Kirsty Ellis and others},
  booktitle = {Robotics: Science and Systems},
  eprint = {2403.12945},
  title = {{DROID}: A Large-Scale In-the-Wild Robot Manipulation Dataset},
  year = {2024},
}
""",
        prompt={
            "query": (
                "Given a video of a robot setup and an instruction, retrieve the video of the robot following the "
                "instruction in the same setup."
            )
        },
    )
