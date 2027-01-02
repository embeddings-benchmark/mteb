from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class WikimediaSpeciesVT2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WikimediaSpeciesVT2IRetrieval",
        description=(
            "Retrieve a certain kind of picture of the animal in a short silent video, for "
            "example a map of where it lives, its eggs, nest, young, skull or a drawing. The "
            "request does not name the animal, and the corpus holds other pictures of the same "
            "animal and the same kinds of picture of other animals."
        ),
        reference="https://commons.wikimedia.org",
        dataset={
            "path": "mteb/WikimediaSpeciesVT2IRetrieval",
            "revision": "11fb1a3933638f498c56f16ddc6e158a00d87221",
        },
        type="Any2AnyRetrieval",
        category="vt2i",
        modalities=["video", "text", "image"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2004-09-10", "2026-12-30"),
        domains=["Encyclopaedic"],
        task_subtypes=[],
        license="multiple",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="multiple",
        bibtex_citation=r"""
@article{morini_wikivideoqa_2026,
  author = {Morini, Marco and Poppi, Tobia and Sarto, Sara and Schiffers, Florian and Cucchiara, Rita and Cornia, Marcella and Baraldi, Lorenzo},
  journal = {arXiv preprint arXiv:2612.04507},
  title = {WikiVideoQA: Linking Videos to Encyclopedic Knowledge},
  url = {https://arxiv.org/abs/2612.04507},
  year = {2026},
}
""",
        prompt={
            "query": "Given a video of an animal and a request for a kind of picture, retrieve the picture of that kind for the same animal."
        },
    )
