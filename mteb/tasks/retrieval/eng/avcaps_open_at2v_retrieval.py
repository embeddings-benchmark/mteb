from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class AVCapsOpenAT2VRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AVCapsOpenAT2VRetrieval",
        description=(
            "Measures whether a model can combine a clip's sound with a caption of what is seen to find "
            "that clip's silent video. Clips are AVCaps (VidOR / YFCC100M Flickr home videos) with an open "
            "Flickr licence, cut to their first 30 seconds; the caption was written with the sound off."
        ),
        reference="https://ieeexplore.ieee.org/document/11029114/",
        dataset={
            "path": "mteb/AVCapsOpenAT2VRetrieval",
            "revision": "b4ba2d1703bab4e6e0351c926154cd2d8b917bde",
        },
        type="Any2AnyRetrieval",
        category="at2v",
        modalities=["audio", "text", "video"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # first Flickr upload of a clip to the release of the AVCaps captions
        date=("2008-04-09", "2025-01-10"),
        domains=["Web", "AudioScene", "Scene"],
        task_subtypes=["Cross-Modal Retrieval"],
        # Captions: CC BY-NC 4.0 (AVCaps). Each clip keeps the licence shown on Flickr, listed per clip on the Hub:
        # CC BY-NC-SA 2.0 310, CC BY 2.0 194, CC BY-NC 2.0 149, CC BY-SA 2.0 118.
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
