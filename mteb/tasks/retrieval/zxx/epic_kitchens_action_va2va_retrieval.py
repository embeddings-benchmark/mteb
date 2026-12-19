from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class EPICKitchensActionVA2VARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EPICKitchensActionVA2VARetrieval",
        description=(
            "Egocentric kitchen action retrieval with sound. The query is an "
            "EPIC-KITCHENS-100 clip of one action (video with its soundtrack), and the "
            "relevant documents are clips of the same verb and noun class recorded by "
            "other participants in other kitchens. Almost all clips (3,778 of 3,800) "
            "also appear, video only, in EPICKitchens100Clustering."
        ),
        reference="https://epic-kitchens.github.io/",
        dataset={
            "path": "mteb/EPICKitchensActionVA2VARetrieval",
            "revision": "6c395adb51d6c252388fdf5898ee3aa10a865f11",
        },
        type="Any2AnyRetrieval",
        category="va2va",
        modalities=["video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2019-01-01", "2020-05-15"),
        domains=["Egocentric", "Activity"],
        task_subtypes=["Activity recognition"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@article{damen_rescaling_2022,
  author = {Damen, Dima and Doughty, Hazel and Farinella, Giovanni Maria and Furnari, Antonino and Kazakos, Evangelos and Ma, Jian and Moltisanti, Davide and Munro, Jonathan and Perrett, Toby and Price, Will and Wray, Michael},
  doi = {10.1007/s11263-021-01531-2},
  journal = {International Journal of Computer Vision},
  number = {1},
  pages = {33--55},
  publisher = {Springer Science and Business Media LLC},
  title = {Rescaling Egocentric Vision: Collection, Pipeline and Challenges for EPIC-KITCHENS-100},
  volume = {130},
  year = {2022},
}
""",
        prompt={
            "query": "Retrieve videos with sound that show the same kitchen action."
        },
    )
