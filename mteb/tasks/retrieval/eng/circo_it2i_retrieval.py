from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class CIRCOIT2IRetrieval(AbsTaskRetrieval):
    # 25 and 50 for CIRCO's mAP@25 and mAP@50. mteb's map_at_k equals CIRCO's mAP@k only when k is at least the
    # number of ground truths (at most 14 here), so map_at_5 and map_at_10 are not CIRCO's.
    k_values = (1, 3, 5, 10, 20, 25, 50, 100, 1000)

    metadata = TaskMetadata(
        name="CIRCOIT2IRetrieval",
        description=(
            "Composed image retrieval on the CIRCO validation split. The query is a COCO photo and a relative "
            "caption describing how the target photo differs from it, and the corpus is the 123,403 photos of the "
            "COCO 2017 unlabeled set. Each query has one or more ground truths (4.2 on average)."
        ),
        reference="https://github.com/miccunifi/CIRCO",
        dataset={
            "path": "mteb/CIRCOIT2IRetrieval",
            "revision": "58d07f6e7a17ffb90bcc89083ad2574cf194cbdc",
        },
        type="Any2AnyRetrieval",
        category="it2i",
        modalities=["image", "text"],
        eval_splits=["validation"],
        eval_langs=["eng-Latn"],
        main_score="map_at_25",
        # Photos: crawled for COCO in Nov 2013 (capture dates unknown). Captions: written for CIRCO, published 2023-03-27.
        date=("2013-11-14", "2023-03-27"),
        domains=["Scene"],
        task_subtypes=["Image Text Retrieval"],
        # Annotations: CC BY-NC 4.0 (CIRCO). Images keep their Flickr licence from COCO: BY-NC-SA 34,217,
        # BY-NC-ND 33,442, BY 20,648, BY-NC 17,163, BY-SA 11,319, BY-ND 6,140, no known restrictions 474.
        # The licence of each image is in attribution.csv in the dataset repo.
        license="multiple",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{baldrati_zero-shot_2023,
  author = {Baldrati, Alberto and Agnolucci, Lorenzo and Bertini, Marco and Del Bimbo, Alberto},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision},
  pages = {15338--15347},
  title = {Zero-Shot Composed Image Retrieval with Textual Inversion},
  year = {2023},
}
""",
        prompt={
            "query": "Retrieve a photo that matches the given photo after applying the described modification."
        },
    )
