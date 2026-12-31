from mteb.abstasks.clustering import AbsTaskClustering
from mteb.abstasks.task_metadata import TaskMetadata


class INatLookalikeSpeciesClustering(AbsTaskClustering):
    metadata = TaskMetadata(
        name="INatLookalikeSpeciesClustering",
        description="Group field photos of plants, fungi, insects, spiders, snails and lizards by species. Each of the 80 species comes with another one of its genus.",
        reference="https://github.com/inaturalist/inaturalist-open-data",
        dataset={
            "path": "mteb/INatLookalikeSpeciesClustering",
            "revision": "a10cebcf843e18de56f04420144980efb8ca1288",
        },
        type="ImageClustering",
        category="i2c",
        modalities=["image"],
        eval_splits=["test"],
        eval_langs=["zxx-Zxxx"],
        main_score="ami",
        # first and last observation
        date=("2026-01-02", "2026-12-26"),
        domains=["Encyclopaedic"],
        task_subtypes=["Object recognition"],
        # 1,810 photos are CC BY 4.0 and 590 are CC0, listed in attribution.csv on the Hub
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        # there is no paper; the AWS registry page of the data asks to cite the dataset
        bibtex_citation=r"""
@misc{inaturalist_licensed_2026,
  author = {{iNaturalist}},
  howpublished = {https://registry.opendata.aws/inaturalist-open-data},
  note = {Snapshot of 27 December 2026},
  title = {{iNaturalist Licensed Observation Images}},
  year = {2026},
}
""",
    )
    input_column_name: str = "image"
    label_column_name: str = "label"
    max_fraction_of_documents_to_embed = None
    cluster_all_documents = True
