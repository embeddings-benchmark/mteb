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
            "other participants in other kitchens."
        ),
        reference="https://epic-kitchens.github.io/",
        dataset={
            "path": "mteb/EPICKitchensActionVA2VARetrieval",
            "revision": "82755912b5cf989816e001b40a1b69a3240004eb",
        },
        type="Any2AnyRetrieval",
        category="va2va",
        modalities=["video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        # the EPIC-KITCHENS-100 extension, filmed about two years after EPIC-KITCHENS-55
        # (2017) and published in 2020; the paper gives no exact dates
        date=("2019-01-01", "2020-07-01"),
        domains=["Egocentric", "Activity"],
        task_subtypes=["Activity recognition"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@article{damen_rescaling_2022,
  author = {Damen, Dima and Doughty, Hazel and Farinella, Giovanni Maria and Furnari, Antonino and Ma, Jian and Kazakos, Evangelos and Moltisanti, Davide and Munro, Jonathan and Perrett, Toby and Price, Will and Wray, Michael},
  journal = {International Journal of Computer Vision (IJCV)},
  title = {Rescaling Egocentric Vision: Collection, Pipeline and Challenges for EPIC-KITCHENS-100},
  volume = {130},
  year = {2022},
}
""",
        prompt={
            "query": "Retrieve videos with sound that show the same kitchen action."
        },
    )
