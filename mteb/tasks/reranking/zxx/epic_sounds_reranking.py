from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_BIBTEX = r"""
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

@article{huh_epic-sounds_2025,
  author = {Huh, Jaesung and Chalk, Jacob and Kazakos, Evangelos and Damen, Dima and Zisserman, Andrew},
  doi = {10.1109/TPAMI.2025.3590390},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  number = {11},
  pages = {9953--9965},
  title = {{EPIC-SOUNDS}: {A} {L}arge-{S}cale {D}ataset of {A}ctions {T}hat {S}ound},
  volume = {47},
  year = {2025},
}
"""


class EPICSoundsA2VReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EPICSoundsA2VReranking",
        description=(
            "Measures whether a model can match the sound of a kitchen action to silent "
            "video of the same kind of action filmed in another kitchen. Queries are "
            "one-second EPIC-SOUNDS audio clips, candidates are silent one-second clips "
            "of other participants, and relevance is the EPIC-SOUNDS class (one of six)."
        ),
        reference="https://epic-kitchens.github.io/epic-sounds/",
        dataset={
            "path": "mteb/EPICSoundsA2VReranking",
            "revision": "8a6a6303ab533654f054b2a5edd29c96a5f608df",
        },
        type="Any2AnyReranking",
        category="a2v",
        modalities=["audio", "video"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2017-05-01", "2020-05-15"),
        domains=["Activity", "Egocentric", "AudioScene"],
        task_subtypes=["Environment Sound Reranking"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Retrieve videos that show the action making this sound."},
    )


class EPICSoundsV2AReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="EPICSoundsV2AReranking",
        description=(
            "Measures whether a model can match silent video of a kitchen action to the "
            "sound of the same kind of action recorded in another kitchen. Queries are "
            "silent one-second EPIC-KITCHENS clips, candidates are one-second EPIC-SOUNDS "
            "audio clips of other participants, and relevance is the EPIC-SOUNDS class "
            "(one of six)."
        ),
        reference="https://epic-kitchens.github.io/epic-sounds/",
        dataset={
            "path": "mteb/EPICSoundsV2AReranking",
            "revision": "c6d50a06a2f5ebf6fae5d1b928460610b8dbd6c5",
        },
        type="Any2AnyReranking",
        category="v2a",
        modalities=["video", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ndcg_at_10",
        date=("2017-05-01", "2020-05-15"),
        domains=["Activity", "Egocentric", "AudioScene"],
        task_subtypes=["Environment Sound Reranking"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Retrieve sounds made by the action shown in this video."},
    )
