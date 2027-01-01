from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class GLDv2I2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="GLDv2I2IRetrieval",
        description="Retrieve names of landmarks based on their image.",
        reference="https://openaccess.thecvf.com/content_CVPR_2020/html/Weyand_Google_Landmarks_Dataset_v2_-_A_Large-Scale_Benchmark_for_Instance-Level_CVPR_2020_paper.html",
        dataset={
            "path": "mteb/gld-v2",
            "revision": "04ec40ce10b27c291cbc329045ecdfd01e06c4a7",
        },
        type="Any2AnyRetrieval",
        category="i2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2017-01-01", "2017-12-31"),
        domains=["Encyclopaedic"],
        task_subtypes=["Image Text Retrieval"],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["image"],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{weyand_google_2020,
  author = {Weyand, Tobias and Araujo, Andre and Cao, Bingyi and Sim, Jack},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month = {June},
  title = {Google Landmarks Dataset v2 - A Large-Scale Benchmark for Instance-Level Recognition and Retrieval},
  year = {2020},
}
""",
    )


class GLDv2MiniI2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="GLDv2MiniI2IRetrieval",
        description=(
            "Given a photo of a landmark, find other photos of the same landmark. The queries were mostly taken with "
            "smartphones, the documents are from Wikimedia Commons. A smaller version of GLDv2I2IRetrieval."
        ),
        reference="https://github.com/cvdfoundation/google-landmark",
        dataset={
            "path": "mteb/GLDv2MiniI2IRetrieval",
            "revision": "80b406b4e6fb9ec5d8c4fac763e3cf2d169fdd32",
        },
        type="Any2AnyRetrieval",
        category="i2i",
        modalities=["image"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # years of the first and the second version of the dataset in Table 1 of the paper
        date=("2017-01-01", "2019-12-31"),
        domains=["Encyclopaedic", "Scene"],
        task_subtypes=["Object recognition"],
        # the labels; the photos are CC0 or public domain
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        adapted_from=["GLDv2I2IRetrieval"],
        prompt={
            "query": "Given a photo of a landmark, retrieve other photos of the same landmark."
        },
        bibtex_citation=r"""
@inproceedings{weyand_google_2020,
  author = {Weyand, Tobias and Araujo, Andre and Cao, Bingyi and Sim, Jack},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  month = {June},
  title = {Google Landmarks Dataset v2 - A Large-Scale Benchmark for Instance-Level Recognition and Retrieval},
  year = {2020},
}
""",
    )
