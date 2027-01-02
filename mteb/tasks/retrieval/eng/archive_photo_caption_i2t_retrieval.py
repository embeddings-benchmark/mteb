from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ArchivePhotoCaptionI2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ArchivePhotoCaptionI2TRetrieval",
        description=(
            "Retrieve the original caption of a news or documentary photo from US public archives: "
            "Farm Security Administration photos of the 1930s and 1940s, NASA photos, and photos of "
            "other federal agencies. The corpus also holds captions of other photos of the same events."
        ),
        reference="https://www.loc.gov/collections/fsa-owi-black-and-white-negatives/",
        dataset={
            "path": "mteb/ArchivePhotoCaptionI2TRetrieval",
            "revision": "2b8c9c223cdba585d5eb8a3f012ad9e60578f6a4",
        },
        type="Any2AnyRetrieval",
        category="i2t",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # from the first FSA photo to the last NASA photo
        date=("1935-06-01", "2026-10-29"),
        domains=["News", "Government"],
        task_subtypes=["Image Text Retrieval"],
        license="multiple",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=None,
        prompt={
            "query": "Find the caption that was written for this news or documentary photo."
        },
        superseded_by="ArchivePhotoCaptionI2TRetrieval.v2",
    )


class ArchivePhotoCaptionI2TRetrievalV2(ArchivePhotoCaptionI2TRetrieval):
    metadata = ArchivePhotoCaptionI2TRetrieval.metadata.model_copy(
        update={
            "name": "ArchivePhotoCaptionI2TRetrieval.v2",
            "description": ArchivePhotoCaptionI2TRetrieval.metadata.description
            + " Version 2 uses the photos and captions that two models agree on.",
            "dataset": {
                "path": "mteb/ArchivePhotoCaptionI2TRetrieval",
                "revision": "0e5b9f449056915265f7e1f4b8255d127e139308",
            },
            "date": ("1935-06-01", "2026-11-08"),
            "adapted_from": ["ArchivePhotoCaptionI2TRetrieval"],
            "superseded_by": None,
        }
    )
