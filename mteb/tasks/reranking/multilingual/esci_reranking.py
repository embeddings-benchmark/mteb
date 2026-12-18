import logging

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

logger = logging.getLogger(__name__)

_EVAL_SPLIT = "test"
_LANGUAGES = {
    "us": ["eng-Latn"],
    "es": ["spa-Latn"],
    "jp": ["jpn-Jpan"],
}

_CITATION = r"""@article{reddy_shopping_2022,
  archiveprefix = {arXiv},
  author = {Chandan K. Reddy and Lluís Màrquez and Fran Valero and Nikhil Rao and Hugo Zaragoza and Sambaran Bandyopadhyay and Arnab Biswas and Anlu Xing and Karthik Subbian},
  eprint = {2206.06588},
  title = {Shopping Queries Dataset: A Large-Scale {ESCI} Benchmark for Improving Product Search},
  year = {2022},
}"""


class ESCIReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ESCIReranking",
        description="Rerank Amazon products by their relevance to a shopping query, in English, Spanish and Japanese. Based on the Shopping Queries Dataset, which labels each product as Exact, Substitute, Complement or Irrelevant (ESCI).",
        reference="https://github.com/amazon-science/esci-data/",
        dataset={
            "path": "mteb/ESCIReranking",
            "revision": "dc2cfaf4fcbf238806a02ae8607786e88112463e",
        },
        type="Reranking",
        category="t2t",
        modalities=["text"],
        eval_splits=[_EVAL_SPLIT],
        eval_langs=_LANGUAGES,
        main_score="map_at_1000",
        date=("2022-06-14", "2022-06-14"),
        domains=["Written"],
        task_subtypes=[],
        license="apache-2.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="created",
        bibtex_citation=_CITATION,
    )
