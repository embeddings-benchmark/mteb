from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class AVCapsOpenAT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVCapsOpenAT2VRetrieval",
        description=(
            "Audio and text to video retrieval on AVCaps clips that have an open Flickr licence. "
            "The query is a clip's soundtrack together with a crowdsourced caption of what is seen, "
            "and the target is the silent video of the same clip. Clips come from VidOR (YFCC100M "
            "Flickr videos) and are cut to their first 30 seconds."
        ),
        reference="https://ieeexplore.ieee.org/document/11029114/",
        dataset={
            "path": "mteb/AVCapsOpenAT2VRetrieval",
            "revision": "51c46efc1e7d3c785770ad8c5bea648e6538059b",
        },
        type="Any2AnyRetrieval",
        category="at2v",
        modalities=["audio", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2008-04-09", "2014-04-28"),
        domains=["Web", "AudioScene", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        prompt={
            "query": "Retrieve the silent video that matches this sound and the description of what is seen."
        },
        bibtex_citation=r"""
@article{sudarsanam_avcaps_2025,
  author = {Sudarsanam, Parthasaarathy and Martin-Morato, Irene and Hakala, Aapo and Virtanen, Tuomas},
  journal = {IEEE Open Journal of Signal Processing},
  pages = {691--704},
  title = {{AVCaps}: An Audio-Visual Dataset with Modality-Specific Captions},
  volume = {6},
  year = {2025},
}
""",
    )
