from __future__ import annotations

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata


class INatCallingSpeciesImageAudioClassification(AbsTaskClassification):
    metadata = TaskMetadata(
        name="INatCallingSpeciesImageAudioClassification",
        description=(
            "Identify the species of a calling animal from a photo and a sound recording of the same iNaturalist "
            "observation. The 75 species are frogs and toads, crickets, katydids, grasshoppers and cicadas, and "
            "train and test observations come from different observers. Photos and recordings are CC0, CC BY or "
            "CC BY-NC, and each keeps its own attribution."
        ),
        reference="https://www.inaturalist.org",
        dataset={
            "path": "mteb/INatCallingSpeciesImageAudioClassification",
            "revision": "afb8cebb517de39df6f6bc530b2c998007edb634",
        },
        type="ImageClassification",
        category="ia2c",
        modalities=["image", "audio"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="accuracy",
        date=("2005-04-30", "2026-12-09"),
        domains=["Bioacoustics", "Nature"],
        task_subtypes=["Species Classification"],
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt="Identify the animal species from the photo and the sound recording of the same observation.",
    )

    input_column_name = ("image", "audio")
    samples_per_label = 16
    n_experiments = 5
