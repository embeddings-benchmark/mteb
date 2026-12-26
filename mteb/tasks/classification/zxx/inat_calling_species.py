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
            "revision": "7fe1cf45cf337c62e00d9c440cc23b1ec24443a7",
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
        # Each photo and sound keeps its iNaturalist licence, listed per item on the Hub.
        # Photos: CC BY-NC 4.0 2,401, CC BY 4.0 445, CC0 113. Sounds: CC BY-NC 4.0 2,393, CC BY 4.0 432, CC0 134.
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
