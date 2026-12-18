from mteb.abstasks.image.image_text_pair_classification import (
    AbsTaskImageTextPairClassification,
)
from mteb.abstasks.task_metadata import TaskMetadata


class AROVisualAttribution(AbsTaskImageTextPairClassification):
    images_column_names = ("image",)
    texts_column_names = ("true_caption", "false_caption")

    metadata = TaskMetadata(
        name="AROVisualAttribution",
        description="Compositionality Evaluation of images to their captions.",
        reference="https://openreview.net/forum?id=KRLUvxh8uaX",
        dataset={
            "path": "mteb/ARO-Visual-Attribution",
            "revision": "25fe9b460426ff67cdb0608a737c94f8f49a901e",
        },
        type="Compositionality",
        category="i2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="text_acc",
        date=(
            "2022-01-01",
            "2022-12-31",
        ),  # Estimated range for the collection of data
        domains=["Encyclopaedic"],
        task_subtypes=["Caption Pairing"],
        license="mit",
        annotations_creators="expert-annotated",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{yuksekgonul_when_2023,
  author = {Yuksekgonul, Mert and Bianchi, Federico and Kalluri, Pratyusha and Jurafsky, Dan and Zou, James},
  booktitle = {The Eleventh International Conference on Learning Representations},
  title = {When and why vision-language models behave like bags-of-words, and what to do about it?},
  year = {2023},
}
""",
        superseded_by="AROVisualAttribution.v2",
    )


class AROVisualAttributionV2(AbsTaskImageTextPairClassification):
    images_column_names = ("image",)
    texts_column_names = ("true_caption", "false_caption")
    _require_unique_winner = True

    metadata = AROVisualAttribution.metadata.model_copy(
        update={
            "name": "AROVisualAttribution.v2",
            "description": (
                "Compositionality evaluation of images and captions that swap "
                "the attributes of two objects. "
                "The previous version credited ties to the true caption. "
                "Version 2 counts a prediction as correct only if the true "
                "caption scores strictly higher than the false caption, as in "
                "the original ARO evaluation."
            ),
            "adapted_from": ["AROVisualAttribution"],
            "superseded_by": None,
        }
    )
