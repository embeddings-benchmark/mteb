from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class INatCallingSpeciesIA2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="INatCallingSpeciesIA2TRetrieval",
        description=(
            "Name the species of a calling animal from a photo and a sound recording of the same iNaturalist "
            "observation. The documents are the common and scientific names of 75 species of frogs, toads, crickets, "
            "katydids, grasshoppers and cicadas."
        ),
        reference="https://www.inaturalist.org",
        dataset={
            "path": "mteb/INatCallingSpeciesIA2TRetrieval",
            "revision": "b3296427311d066a28de8297177615ba7184534d",
        },
        type="Any2AnyRetrieval",
        category="ia2t",
        modalities=["image", "audio", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2005-04-30", "2026-12-06"),
        domains=["Bioacoustics", "Nature"],
        task_subtypes=["Species Classification"],
        # Each photo and sound keeps its iNaturalist licence, listed per item on the Hub: CC BY-NC 4.0, CC BY 4.0 or CC0
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Identify the animal species from the photo and the sound recording of the same observation."
        },
        adapted_from=["INatCallingSpeciesImageAudioClassification"],
    )
