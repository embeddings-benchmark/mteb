from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class FSCOCOIT2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="FSCOCOIT2IRetrieval",
        description=(
            "Find a photo from a freehand sketch of it and a short description. Both were made from memory by the "
            "same person, one of 100 people without art training. The documents are the MS-COCO photos of the "
            "FS-COCO test split, without those that have a NoDerivs licence."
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
@misc{chowdhury_fscoco_2022,
  archiveprefix = {arXiv},
  author = {Pinaki Nath Chowdhury and Aneeshan Sain and Ayan Kumar Bhunia and Tao Xiang and Yulia Gryaditskaya and Yi-Zhe Song},
  eprint = {2203.02113},
  primaryclass = {cs.CV},
  title = {FS-COCO: Towards Understanding of Freehand Sketches of Common Objects in Context},
  url = {https://arxiv.org/abs/2203.02113},
  year = {2022},
}
""",
        prompt={
            "query": "Given a freehand sketch and a short description of a scene, retrieve the photo that was drawn."
        },
    )
