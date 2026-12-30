from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ABOListingIT2ITRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ABOListingIT2ITRetrieval",
        description=(
            "Find the same product in an English shop. The query is an Amazon listing from another marketplace, a "
            "photo and a title in Spanish, French, Italian, German, Dutch or another language. The documents are "
            "English listings with a different photo, mostly of similar products such as shoes and rings. The listings "
            "are from Amazon Berkeley Objects."
        ),
        reference="https://amazon-berkeley-objects.s3.amazonaws.com/index.html",
        dataset={
            "path": "mteb/ABOListingIT2ITRetrieval",
            "revision": "3fad89e40c9ae58a3291d851714be5bb975f6554",
        },
        type="Any2AnyRetrieval",
        category="it2it",
        modalities=["image", "text"],
        eval_splits=["test"],
        eval_langs=[
            "deu-Latn",
            "eng-Latn",
            "fra-Latn",
            "ita-Latn",
            "jpn-Jpan",
            "nld-Latn",
            "pol-Latn",
            "spa-Latn",
            "swe-Latn",
            "tur-Latn",
        ],
        main_score="ndcg_at_10",
        # the listings have no dates; this is when the paper that presents them was put on arXiv
        date=("2021-10-12", "2021-10-12"),
        domains=["E-commerce", "Web", "Written"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@article{collins_abo_2022,
  author = {Collins, Jasmine and Goel, Shubham and Deng, Kenan and Luthra, Achleshwar and Xu, Leon and Gundogdu, Erhan and Zhang, Xi and Yago Vicente, Tomas F and Dideriksen, Thomas and Arora, Himanshu and Guillaumin, Matthieu and Malik, Jitendra},
  journal = {CVPR},
  title = {ABO: Dataset and Benchmarks for Real-World 3D Object Understanding},
  year = {2022},
}
""",
        prompt={
            "query": "Given the photo and title of a product listing, retrieve the English listing of the same product."
        },
    )
