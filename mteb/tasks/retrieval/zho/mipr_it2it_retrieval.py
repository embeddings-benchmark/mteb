from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class MIPRIT2ITRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MIPRIT2ITRetrieval",
        description=(
            "MIPR (Multimodal Intent-to-Product Retrieval) is built from real Taobao "
            "search logs. Each query pairs a photo of the user's situation with a "
            "question in Chinese that states a need without naming the product that "
            "would solve it. The corpus holds Taobao product listings (image and "
            "title), and the goal is to retrieve the products that satisfy the need, "
            "which often come from several product categories. Relevance is graded "
            "with the gains the paper uses for nDCG: 2 for optimal solutions (L1), 1 "
            "for suboptimal solutions (L2) and 0 for every other product."
        ),
        reference="https://arxiv.org/abs/2611.22509",
        dataset={
            "path": "whybe-choi/MIPRIT2ITRetrieval",
            "revision": "23779912d415cbc4f01a7202f99ab6a67e0e0790",
        },
        type="Any2AnyRetrieval",
        category="it2it",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=["cmn-Hans"],
        main_score="ndcg_at_10",
        date=("2026-01-01", "2026-10-13"),
        domains=["E-commerce", "Web"],
        task_subtypes=["Image Text Retrieval", "Query-Product Relevance"],
        license="apache-2.0",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{li_mipr_2026,
  archiveprefix = {arXiv},
  author = {Li, Qiang and Lu, Xuan and Ruan, Jian and Lin, Manxi and Chen, Jiacheng and Shen, Wen and Wei, Zhihua and Shen, Xiaoyu and Ou, Dan and Kong, Xiangheng and Zheng, Junjun},
  eprint = {2611.22509},
  primaryclass = {cs.IR},
  title = {MIPR: A Benchmark for Reasoning-Intensive Multimodal Intent-to-Product Retrieval with Multi-Category Solutions},
  year = {2026},
}
""",
    )


class MIPRMiniIT2ITRetrieval(AbsTaskRetrieval):
    metadata = MIPRIT2ITRetrieval.metadata.model_copy(
        update={
            "name": "MIPRMiniIT2ITRetrieval",
            "description": (
                "A smaller version of MIPRIT2ITRetrieval. Given a photo of a situation and "
                "a question in Chinese that states a need, find the Taobao products (image "
                "and title) that meet it. It has 700 random queries, all their relevant "
                "products and random other products, 8,000 in total."
            ),
            "dataset": {
                "path": "mteb/MIPRMiniIT2ITRetrieval",
                "revision": "a4144c9114a9f4f110aa58c19bb965a5163300be",
            },
            "adapted_from": ["MIPRIT2ITRetrieval"],
        }
    )
