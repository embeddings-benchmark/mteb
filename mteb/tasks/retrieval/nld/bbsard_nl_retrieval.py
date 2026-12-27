from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class BBSARDNLRetrieval(AbsTaskRetrieval):
    ignore_identical_ids = True

    metadata = TaskMetadata(
        name="bBSARDNLRetrieval",
        description="Building on the Belgian Statutory Article Retrieval Dataset (BSARD) in French, we introduce the "
        "bilingual version of this dataset, bBSARD. The dataset contains parallel Belgian statutory "
        "articles in both French and Dutch, along with legal questions from BSARD and their Dutch "
        "translation.",
        reference="https://aclanthology.org/2025.regnlp-1.3.pdf",
        dataset={
            "path": "clips/mteb-nl-bbsard",
            "revision": "52027c212ba9765a3e9737c9cbf9a06ae83cbb93",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["nld-Latn"],
        main_score="ndcg_at_10",
        date=("2021-05-01", "2021-08-26"),
        domains=["Legal", "Written"],
        task_subtypes=[],
        license="cc-by-nc-sa-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{lotfi_bilingual_2025,
  title = {Bilingual {BSARD}: Extending Statutory Article Retrieval to {D}utch},
  author = {Lotfi, Ehsan  and
      Banar, Nikolay  and
      Yuzbashyan, Nerses  and
      Daelemans, Walter},
  editor = {Gokhan, Tuba  and
      Wang, Kexin  and
      Gurevych, Iryna  and
      Briscoe, Ted},
  booktitle = {Proceedings of the 1st Regulatory {NLP} Workshop ({R}eg{NLP} 2025)},
  month = jan,
  year = {2025},
  address = {Abu Dhabi, UAE},
  publisher = {Association for Computational Linguistics},
  url = {https://aclanthology.org/2025.regnlp-1.3/},
  pages = {10--21},
}
""",
        prompt={
            "query": "Gegeven een juridische vraag, haal documenten op die kunnen helpen bij het beantwoorden van de vraag"
        },
        superseded_by="bBSARDNLRetrieval.v2",
    )


class BBSARDNLRetrievalv2(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="bBSARDNLRetrieval.v2",
        description="Given a legal question from a Belgian citizen, retrieve the relevant articles of Belgian law. "
        "This version uses the articles and relevance annotations of bLLeQA, which extends and corrects bBSARD, for "
        "the 590 questions that are in both datasets. The questions come from all bLLeQA splits and were translated "
        "from French by an LLM, then reviewed and corrected by a bilingual legal expert, who also checked that the "
        "cited articles support the answers. The articles are the official Dutch texts.",
        reference="https://aclanthology.org/2026.knowfm-1.4/",
        dataset={
            "path": "clips-hub/mteb-nl-bbsard-v2",
            "revision": "14f03c3776ba5149a7e241604f13c1677f49b50a",
        },
        type="Retrieval",
        category="t2t",
        modalities=["text"],
        eval_splits=["test"],
        eval_langs=["nld-Latn"],
        main_score="ndcg_at_10",
        # BSARD was collected from May 2021, its extension LLeQA in March 2023
        date=("2021-05-01", "2023-03-31"),
        domains=["Legal", "Written"],
        task_subtypes=["Article retrieval"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="expert-annotated",
        dialect=["nl-BE"],
        # articles: found (official Dutch texts), questions: machine-translated and human-edited
        sample_creation="multiple",
        adapted_from=["bBSARDNLRetrieval"],
        bibtex_citation=r"""
@inproceedings{banar_blleqa_2026,
  address = {San Diego, California, United States},
  author = {Banar, Nikolay  and
Lotfi, Ehsan  and
Van Nooten, Jens  and
Kliocaite, Marija  and
Daelemans, Walter},
  booktitle = {Proceedings of the 4th Workshop on Towards Knowledgeable Foundation Models ({K}now{FM} 2026)},
  doi = {10.18653/v1/2026.knowfm-1.4},
  editor = {Chen, Canyu  and
Zhang, Yuji  and
Li, Zoey Sha  and
Wang, Zihan  and
Wang, Qineng  and
Su, Jinyan  and
Kargupta, Priyanka  and
Marjanovi{\'c}, Sara Vera  and
Pan, Jeff Z.  and
Bansal, Mohit  and
Augenstein, Isabelle  and
Han, Jiawei  and
Ji, Heng  and
Li, Manling},
  isbn = {979-8-89176-403-3},
  month = jul,
  pages = {34--59},
  publisher = {Association for Computational Linguistics},
  title = {b{LL}e{QA}: Benchmarking {LLM}s for Grounded Legal Question-Answering in {F}rench and {D}utch},
  url = {https://aclanthology.org/2026.knowfm-1.4/},
  year = {2026},
}
""",
        prompt={
            "query": "Gegeven een juridische vraag, haal documenten op die kunnen helpen bij het beantwoorden van de vraag"
        },
    )
