from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class FSCOCOIT2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FSCOCOIT2IRetrieval",
        description=(
            "Find a photo from a freehand sketch of it and a short description. Both were made from memory by the "
            "same person, one of 100 non-artists. The documents are 2,013 MS-COCO photos of the FS-COCO test split. "
            "Photos with a NoDerivs licence are left out. The queries are a random sample of the sketches of these photos."
        ),
        reference="https://fscoco.github.io/",
        dataset={
            "path": "mteb/FSCOCOIT2IRetrieval",
            "revision": "e816cf49fc0202322e9cb60fa13975440fd8336c",
        },
        type="Any2AnyRetrieval",
        category="it2i",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        # date_captured of the photos in MS-COCO to the arXiv paper with the sketches
        date=("2013-11-14", "2022-03-04"),
        domains=["Scene", "Web"],
        task_subtypes=["Image Text Retrieval"],
        # CC BY-NC 4.0 for the sketches and descriptions; each photo keeps its CC licence, listed in attribution.csv on the Hub
        license="multiple",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{chowdhury_fscoco_2022,
  author = {Chowdhury, Pinaki Nath and Sain, Aneeshan and Bhunia, Ayan Kumar and Xiang, Tao and Gryaditskaya, Yulia and Song, Yi-Zhe},
  booktitle = {Computer Vision -- ECCV 2022},
  doi = {10.1007/978-3-031-20074-8_15},
  pages = {253--270},
  publisher = {Springer Nature Switzerland},
  title = {FS-COCO: Towards Understanding of Freehand Sketches of Common Objects in Context},
  year = {2022},
}
""",
        prompt={
            "query": "Given a freehand sketch and a short description of a scene, retrieve the photo that was drawn."
        },
    )
