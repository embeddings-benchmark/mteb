from __future__ import annotations

from typing import TYPE_CHECKING

from mteb.benchmarks.benchmark import (
    Benchmark,
    BenchmarkAggregation,
    CustomGroup,
    CustomGrouping,
    HUMEBenchmark,
    MIEBBenchmark,
    VidoreBenchmark,
)
from mteb.get_tasks import MTEBTasks, get_task, get_tasks

if TYPE_CHECKING:
    from collections.abc import Iterable

    from mteb.abstasks.abstask import AbsTask

MMTEB_CITATION = r"""@article{enevoldsen_mmteb_2025,
  author = {Kenneth Enevoldsen and Isaac Chung and Imene Kerboua and Márton Kardos and Ashwin Mathur and David Stap and Jay Gala and Wissam Siblini and Dominik Krzemiński and Genta Indra Winata and Saba Sturua and Saiteja Utpala and Mathieu Ciancone and Marion Schaeffer and Gabriel Sequeira and Diganta Misra and Shreeya Dhakal and Jonathan Rystrøm and Roman Solomatin and Ömer Çağatan and Akash Kundu and Martin Bernstorff and Shitao Xiao and Akshita Sukhlecha and Bhavish Pahwa and Rafał Poświata and Kranthi Kiran GV and Shawon Ashraf and Daniel Auras and Björn Plüster and Jan Philipp Harries and Loïc Magne and Isabelle Mohr and Mariya Hendriksen and Dawei Zhu and Hippolyte Gisserot-Boukhlef and Tom Aarsen and Jan Kostkan and Konrad Wojtasik and Taemin Lee and Marek Šuppa and Crystina Zhang and Roberta Rocca and Mohammed Hamdy and Andrianos Michail and John Yang and Manuel Faysse and Aleksei Vatolin and Nandan Thakur and Manan Dey and Dipam Vasani and Pranjal Chitale and Simone Tedeschi and Nguyen Tai and Artem Snegirev and Michael Günther and Mengzhou Xia and Weijia Shi and Xing Han Lù and Jordan Clive and Gayatri Krishnakumar and Anna Maksimova and Silvan Wehrli and Maria Tikhonova and Henil Panchal and Aleksandr Abramov and Malte Ostendorff and Zheng Liu and Simon Clematide and Lester James Miranda and Alena Fenogenova and Guangyu Song and Ruqiya Bin Safi and Wen-Ding Li and Alessia Borghini and Federico Cassano and Hongjin Su and Jimmy Lin and Howard Yen and Lasse Hansen and Sara Hooker and Chenghao Xiao and Vaibhav Adlakha and Orion Weller and Siva Reddy and Niklas Muennighoff},
  doi = {10.48550/arXiv.2502.13595},
  journal = {arXiv preprint arXiv:2502.13595},
  publisher = {arXiv},
  title = {MMTEB: Massive Multilingual Text Embedding Benchmark},
  url = {https://arxiv.org/abs/2502.13595},
  year = {2025},
}"""

MTEB_EN = Benchmark(
    name="MTEB(eng, v2)",
    version="v2",
    aliases=["MTEB(eng)"],
    display_name="English",
    icon="https://github.com/lipis/flag-icons/raw/refs/heads/main/flags/4x3/us.svg",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                "ArguAna",
                "ArXivHierarchicalClusteringP2P",
                "ArXivHierarchicalClusteringS2S",
                "AskUbuntuDupQuestions",
                "BIOSSES",
                "Banking77Classification",
                "BiorxivClusteringP2P.v2",
                "CQADupstackGamingRetrieval",
                "CQADupstackUnixRetrieval",
                "ClimateFEVERHardNegatives",
                "FEVERHardNegatives",
                "FiQA2018",
                "HotpotQAHardNegatives",
                "ImdbClassification",
                "MTOPDomainClassification",
                "MassiveIntentClassification",
                "MassiveScenarioClassification",
                "MedrxivClusteringP2P.v2",
                "MedrxivClusteringS2S.v2",
                "MindSmallReranking",
                "SCIDOCS",
                "SICK-R",
                "STS12",
                "STS13",
                "STS14",
                "STS15",
                "STSBenchmark",
                "SprintDuplicateQuestions",
                "StackExchangeClustering.v2",
                "StackExchangeClusteringP2P.v2",
                "TRECCOVID",
                "Touche2020Retrieval.v3",
                "ToxicConversationsClassification",
                "TweetSentimentExtractionClassification",
                "TwentyNewsgroupsClustering.v2",
                "TwitterSemEval2015",
                "TwitterURLCorpus",
                "SummEvalSummarization.v2",
            ],
            languages=["eng"],
            eval_splits=["test"],
            exclusive_language_filter=True,
        )
        + (
            get_task(
                "AmazonCounterfactualClassification",
                eval_splits=["test"],
                hf_subsets=["en"],
            ),
            get_task("STS17", eval_splits=["test"], hf_subsets=["en-en"]),
            get_task("STS22.v2", eval_splits=["test"], hf_subsets=["en"]),
        ),
    ),
    description="English text embedding quality across classification, clustering, retrieval, reranking, pair classification, and semantic similarity, prioritizing tasks not commonly used for fine-tuning to give a more realistic estimate of generalization performance. The original v1 leaderboard is available under [MTEB(eng, v1)](http://mteb-leaderboard.hf.space/?benchmark_name=MTEB%28eng%2C+v1%29).",
    citation=MMTEB_CITATION,
    contacts=["KennethEnevoldsen", "Muennighoff"],
)

MTEB_ENG_CLASSIC = Benchmark(
    name="MTEB(eng, v1)",
    version="v1",
    aliases=["MTEB(eng, classic)", "MTEB"],
    display_name="English",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/gb.svg",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                "AmazonPolarityClassification",
                "AmazonReviewsClassification",
                "ArguAna",
                "ArxivClusteringP2P",
                "ArxivClusteringS2S",
                "AskUbuntuDupQuestions",
                "BIOSSES",
                "Banking77Classification",
                "BiorxivClusteringP2P",
                "BiorxivClusteringS2S",
                "CQADupstackRetrieval",
                "ClimateFEVER",
                "DBPedia",
                "EmotionClassification",
                "FEVER",
                "FiQA2018",
                "HotpotQA",
                "ImdbClassification",
                "MTOPDomainClassification",
                "MTOPIntentClassification",
                "MassiveIntentClassification",
                "MassiveScenarioClassification",
                "MedrxivClusteringP2P",
                "MedrxivClusteringS2S",
                "MindSmallReranking",
                "NFCorpus",
                "NQ",
                "QuoraRetrieval",
                "RedditClustering",
                "RedditClusteringP2P",
                "SCIDOCS",
                "SICK-R",
                "STS12",
                "STS13",
                "STS14",
                "STS15",
                "STS16",
                "STSBenchmark",
                "SciDocsRR",
                "SciFact",
                "SprintDuplicateQuestions",
                "StackExchangeClustering",
                "StackExchangeClusteringP2P",
                "StackOverflowDupQuestions",
                "SummEval",
                "TRECCOVID",
                "Touche2020",
                "ToxicConversationsClassification",
                "TweetSentimentExtractionClassification",
                "TwentyNewsgroupsClustering",
                "TwitterSemEval2015",
                "TwitterURLCorpus",
            ],
            languages=["eng"],
            eval_splits=["test"],
        )
        + get_tasks(tasks=["MSMARCO"], languages=["eng"], eval_splits=["dev"])
        + (
            get_task(
                "AmazonCounterfactualClassification",
                eval_splits=["test"],
                hf_subsets=["en"],
            ),
            get_task(
                "STS17",
                eval_splits=["test"],
                hf_subsets=["en-en"],
            ),
            get_task("STS22", eval_splits=["test"], hf_subsets=["en"]),
        )
    ),
    description="English text embedding quality across classification, clustering, retrieval, reranking, pair classification, and semantic similarity. We recommend using [MTEB(eng, v2)](http://mteb-leaderboard.hf.space/?benchmark_name=MTEB%28eng%2C+v2%29) instead, which resolves [a known scoring bug](https://github.com/embeddings-benchmark/mteb/issues/1156), uses updated task versions, and removes common fine-tuning datasets such as MSMARCO for more comparable scores.",
    citation=r"""
@inproceedings{muennighoff_mteb_2023,
  address = {Dubrovnik, Croatia},
  author = {Muennighoff, Niklas and Tazi, Nouamane and Magne, Loic and Reimers, Nils},
  booktitle = {Proceedings of the 17th Conference of the {E}uropean Chapter of the {A}ssociation for {C}omputational {L}inguistics},
  doi = {10.18653/v1/2023.eacl-main.148},
  editor = {Vlachos, Andreas and Augenstein, Isabelle},
  month = {may},
  pages = {2014--2037},
  publisher = {Association for Computational Linguistics},
  title = {{MTEB}: Massive Text Embedding Benchmark},
  url = {https://aclanthology.org/2023.eacl-main.148/},
  year = {2023},
}
""",
    contacts=["Muennighoff"],
    superseded_by=["MTEB(eng, v2)"],
)

MTEB_MAIN_RU = Benchmark(
    name="MTEB(rus, v1)",
    version="v1",
    aliases=["MTEB(rus)"],
    display_name="Russian",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/ru.svg",
    tasks=MTEBTasks(
        get_tasks(
            languages=["rus"],
            tasks=[
                # Classification
                "GeoreviewClassification",
                "HeadlineClassification",
                "InappropriatenessClassification",
                "KinopoiskClassification",
                "MassiveIntentClassification",
                "MassiveScenarioClassification",
                "RuReviewsClassification",
                "RuSciBenchGRNTIClassification",
                "RuSciBenchOECDClassification",
                # Clustering
                "GeoreviewClusteringP2P",
                "RuSciBenchGRNTIClusteringP2P",
                "RuSciBenchOECDClusteringP2P",
                # MultiLabelClassification
                "CEDRClassification",
                "SensitiveTopicsClassification",
                # PairClassification
                "TERRa",
                # Reranking
                "MIRACLReranking",
                "RuBQReranking",
                # Retrieval
                "MIRACLRetrieval",
                "RiaNewsRetrieval",
                "RuBQRetrieval",
                # STS
                "RUParaPhraserSTS",
                "STS22",
            ],
        )
        + get_tasks(
            tasks=["RuSTSBenchmarkSTS"],
            eval_splits=["test"],
        )
    ),
    description="Russian text embedding quality across classification, clustering, reranking, pair classification, retrieval, and semantic similarity, including novel Russian-specific tasks in each category.",
    reference="https://aclanthology.org/2023.eacl-main.148/",
    citation=r"""
@inproceedings{snegirev_russian-focused_2025,
  address = {Albuquerque, New Mexico},
  author = {Snegirev, Artem and Tikhonova, Maria and Anna, Maksimova and Fenogenova, Alena and Abramov, Aleksandr},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the {A}mericas Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies (Volume 1: Long Papers)},
  doi = {10.18653/v1/2025.naacl-long.12},
  editor = {Chiruzzo, Luis and Ritter, Alan and Wang, Lu},
  isbn = {979-8-89176-189-6},
  month = {apr},
  pages = {236--254},
  publisher = {Association for Computational Linguistics},
  title = {The {R}ussian-focused embedders' exploration: ru{MTEB} benchmark and {R}ussian embedding model design},
  url = {https://aclanthology.org/2025.naacl-long.12/},
  year = {2025},
}
""",
    contacts=["Samoed", "artemsnegirev", "Drozhzhinastya"],
    superseded_by=["MTEB(rus, v1.1)"],
)

MTEB_MAIN_RU_v1_1 = Benchmark(
    name="MTEB(rus, v1.1)",
    version="v1.1",
    display_name="Russian",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/ru.svg",
    tasks=MTEBTasks(
        get_tasks(
            languages=["rus"],
            tasks=[
                # Classification
                "GeoreviewClassification",
                "HeadlineClassification",
                "InappropriatenessClassification",
                "KinopoiskClassification",
                "MassiveIntentClassification",
                "MassiveScenarioClassification",
                "RuReviewsClassification",
                "RuSciBenchGRNTIClassification",
                "RuSciBenchOECDClassification",
                # Clustering
                "GeoreviewClusteringP2P",
                "RuSciBenchGRNTIClusteringP2P",
                "RuSciBenchOECDClusteringP2P",
                # MultiLabelClassification
                "CEDRClassification",
                "SensitiveTopicsClassification",
                # PairClassification
                "TERRa",
                # Reranking
                "MIRACLReranking",
                "RuBQReranking",
                # Retrieval
                "MIRACLRetrievalHardNegatives.v2",
                "RiaNewsRetrievalHardNegatives.v2",
                "RuBQRetrieval",
                # STS
                "RUParaPhraserSTS",
                "STS22",
            ],
        )
        + get_tasks(
            tasks=["RuSTSBenchmarkSTS"],
            eval_splits=["test"],
        )
    ),
    description="Russian text embedding quality across classification, clustering, reranking, pair classification, retrieval, and semantic similarity. In v1.1, MIRACLRetrieval and RiaNewsRetrieval were replaced with their HardNegatives variants (v2), which include improved default prompts.",
    reference="https://aclanthology.org/2023.eacl-main.148/",
    citation=r"""
@inproceedings{snegirev_russian-focused_2025,
  address = {Albuquerque, New Mexico},
  author = {Snegirev, Artem and Tikhonova, Maria and Anna, Maksimova and Fenogenova, Alena and Abramov, Aleksandr},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the {A}mericas Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies (Volume 1: Long Papers)},
  doi = {10.18653/v1/2025.naacl-long.12},
  editor = {Chiruzzo, Luis and Ritter, Alan and Wang, Lu},
  isbn = {979-8-89176-189-6},
  month = {apr},
  pages = {236--254},
  publisher = {Association for Computational Linguistics},
  title = {The {R}ussian-focused embedders' exploration: ru{MTEB} benchmark and {R}ussian embedding model design},
  url = {https://aclanthology.org/2025.naacl-long.12/},
  year = {2025},
}
""",
    contacts=["Samoed", "artemsnegirev", "Drozhzhinastya"],
)

RU_SCI_BENCH = Benchmark(
    name="RuSciBench",
    tasks=get_tasks(
        tasks=[
            # BitextMining
            "RuSciBenchBitextMining.v2",
            # Classification
            "RuSciBenchCoreRiscClassification",
            "RuSciBenchGRNTIClassification.v2",
            "RuSciBenchOECDClassification.v2",
            "RuSciBenchPubTypeClassification",
            # Retrieval
            "RuSciBenchCiteRetrieval",
            "RuSciBenchCociteRetrieval",
            # Regression
            "RuSciBenchCitedCountRegression",
            "RuSciBenchYearPublRegression",
        ],
    ),
    description="Scientific text embedding quality in Russian and English across bitext mining, classification, retrieval, and regression tasks, using data sourced from eLibrary, Russia's largest electronic library of scientific publications.",
    reference="https://link.springer.com/article/10.1134/S1064562424602191",
    citation=r"""
@article{vatolin_ruscibench_2024,
  author = {Vatolin, A. and Gerasimenko, N. and Ianina, A. and Vorontsov, K.},
  doi = {10.1134/S1064562424602191},
  issn = {1531-8362},
  journal = {Doklady Mathematics},
  month = {12},
  number = {1},
  pages = {S251--S260},
  title = {RuSciBench: Open Benchmark for Russian and English Scientific Document Representations},
  url = {https://doi.org/10.1134/S1064562424602191},
  volume = {110},
  year = {2024},
}
""",
)

MTEB_RETRIEVAL_WITH_INSTRUCTIONS = Benchmark(
    name="FollowIR",
    aliases=["MTEB(Retrieval w/Instructions)"],
    display_name="Instruction Following",
    tasks=get_tasks(
        tasks=[
            "Robust04InstructionRetrieval",
            "News21InstructionRetrieval",
            "Core17InstructionRetrieval",
        ]
    ),
    description="Instruction-following retrieval quality, measuring how well models retrieve relevant documents when given detailed natural language instructions alongside queries.",
    reference="https://aclanthology.org/2025.naacl-long.597/",
    citation=r"""
@inproceedings{weller_followir_2025,
  address = {Albuquerque, New Mexico},
  author = {Weller, Orion and Chang, Benjamin and MacAvaney, Sean and Lo, Kyle and Cohan, Arman and Van Durme, Benjamin and Lawrie, Dawn and Soldaini, Luca},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the {A}mericas Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies (Volume 1: Long Papers)},
  doi = {10.18653/v1/2025.naacl-long.597},
  editor = {Chiruzzo, Luis and Ritter, Alan and Wang, Lu},
  isbn = {979-8-89176-189-6},
  month = {apr},
  pages = {11926--11942},
  publisher = {Association for Computational Linguistics},
  title = {{F}ollow{IR}: Evaluating and Teaching Information Retrieval Models to Follow Instructions},
  url = {https://aclanthology.org/2025.naacl-long.597/},
  year = {2025},
}
""",
)

MTEB_RETRIEVAL_WITH_DOMAIN_INSTRUCTIONS = Benchmark(
    name="IFIR",
    display_name="IFIR",
    tasks=get_tasks(
        tasks=[
            "IFIRAila",
            "IFIRCds",
            "IFIRFiQA",
            "IFIRFire",
            "IFIRNFCorpus",
            "IFIRPm",
            "IFIRScifact",
        ]
    ),
    description="Instruction-following retrieval quality in expert domains including healthcare, finance, and legal, where queries are paired with domain-specific natural language instructions.",
    reference="https://arxiv.org/abs/2503.04644",
    citation=r"""
@inproceedings{song_ifir_2025,
  author = {Song, Tingyu and Gan, Guo and Shang, Mingsheng and Zhao, Yilun},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)},
  pages = {10186--10204},
  title = {IFIR: A Comprehensive Benchmark for Evaluating Instruction-Following in Expert-Domain Information Retrieval},
  year = {2025},
}
""",
)

MTEB_RETRIEVAL_LAW = Benchmark(
    # This benchmark is likely in the need of an update
    name="MTEB(Law, v1)",
    version="v1",
    aliases=["MTEB(law)"],
    display_name="Legal",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-map-library.svg",
    tasks=get_tasks(
        tasks=[
            "AILACasedocs",
            "AILAStatutes",
            "LegalSummarization",
            "GerDaLIRSmall",
            "LeCaRDv2",
            "LegalBenchConsumerContractsQA",
            "LegalBenchCorporateLobbying",
            "LegalQuAD",
        ]
    ),
    description="Legal document retrieval across case documents, statutes, legal Q&A, and legal summarization in multiple languages.",
    reference=None,
    citation=None,
)

MTEB_RETRIEVAL_MEDICAL = Benchmark(
    name="MTEB(Medical, v1)",
    version="v1",
    aliases=["MTEB(Medical)"],
    display_name="Medical",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-map-hospital.svg",
    tasks=get_tasks(
        tasks=[
            "CUREv1",
            "NFCorpus",
            "TRECCOVID",
            "TRECCOVID-PL",
            "SciFact",
            "SciFact-PL",
            "MedicalQARetrieval",
            "PublicHealthQA",
            "MedrxivClusteringP2P.v2",
            "MedrxivClusteringS2S.v2",
            "CmedqaRetrieval",
            "CMedQAv2-reranking",
        ],
    ),
    description="Medical information retrieval across clinical, biomedical, and consumer health domains, spanning retrieval, reranking, and clustering tasks.",
    reference=None,
    citation=None,
)

MTEB_MINERS_BITEXT_MINING = Benchmark(
    name="MINERSBitextMining",
    tasks=get_tasks(
        tasks=[
            "BUCC",
            "LinceMTBitextMining",
            "NollySentiBitextMining",
            "NusaXBitextMining",
            "NusaTranslationBitextMining",
            "PhincBitextMining",
            "Tatoeba",
        ]
    ),
    description="Multilingual bitext mining quality across diverse language pairs, drawn from the MINERS benchmark for evaluating semantic retrieval in multilingual settings.",
    reference="https://aclanthology.org/2024.findings-emnlp.155/",
    citation=r"""
@inproceedings{winata_miners_2024,
  address = {Miami, Florida, USA},
  author = {Winata, Genta Indra and Zhang, Ruochen and Adelani, David Ifeoluwa},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2024},
  doi = {10.18653/v1/2024.findings-emnlp.155},
  editor = {Al-Onaizan, Yaser and Bansal, Mohit and Chen, Yun-Nung},
  month = {nov},
  pages = {2742--2766},
  publisher = {Association for Computational Linguistics},
  title = {{MINERS}: Multilingual Language Models as Semantic Retrievers},
  url = {https://aclanthology.org/2024.findings-emnlp.155/},
  year = {2024},
}
""",
)

SEB = Benchmark(
    name="MTEB(Scandinavian, v1)",
    version="v1",
    display_name="Scandinavian",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/dk.svg",
    language_view=["dan-Latn", "swe-Latn", "nno-Latn", "nob-Latn"],
    tasks=get_tasks(
        tasks=[
            # Bitext
            "BornholmBitextMining",
            "NorwegianCourtsBitextMining",
            # Classification
            "AngryTweetsClassification",
            "DanishPoliticalCommentsClassification",
            "DalajClassification",
            "DKHateClassification",
            "LccSentimentClassification",
            "MassiveIntentClassification",
            "MassiveScenarioClassification",
            "NordicLangClassification",
            "NoRecClassification",
            "NorwegianParliamentClassification",
            "ScalaClassification",
            "SwedishSentimentClassification",
            "SweRecClassification",
            # Retrieval
            "DanFeverRetrieval",
            "NorQuadRetrieval",
            "SNLRetrieval",
            "SwednRetrieval",
            "SweFaqRetrieval",
            "TV2Nordretrieval",
            "TwitterHjerneRetrieval",
            # Clustering
            "SNLHierarchicalClusteringS2S",
            "SNLHierarchicalClusteringP2P",
            "SwednClusteringP2P",
            "SwednClusteringS2S",
            "VGHierarchicalClusteringS2S",
            "VGHierarchicalClusteringP2P",
        ],
        languages=["dan", "swe", "nno", "nob"],
    ),
    description="Scandinavian text embedding quality covering Danish, Swedish, Norwegian Bokmål, and Nynorsk and spanning classification, clustering, retrieval as well as bitext  tasks across dialects or written forms. Superseded by MTEB(Scandinavian, v1.1), which removes the SweDN tasks following a takedown request and TwitterHjerneRetrieval due to low quality.",
    reference="https://kennethenevoldsen.github.io/scandinavian-embedding-benchmark/",
    citation=r"""
@article{enevoldsen_scandinavian_2024,
  author = {Enevoldsen, Kenneth and Kardos, Márton and Muennighoff, Niklas and Nielbo, Kristoffer},
  language = {en},
  month = feb,
  shorttitle = {The {Scandinavian} {Embedding} {Benchmarks}},
  title = {The {Scandinavian} {Embedding} {Benchmarks}: {Comprehensive} {Assessment} of {Multilingual} and {Monolingual} {Text} {Embedding}},
  url = {https://openreview.net/forum?id=pJl_i7HIA72},
  urldate = {2024-04-12},
  year = {2024},
}
""",
    contacts=["KennethEnevoldsen", "x-tabdeveloping", "Samoed"],
    superseded_by=["MTEB(Scandinavian, v1.1)"],
)

# SweDN tasks were removed following a takedown request from the rights holder
_swedn_tasks = {
    "SwednRetrieval",
    "SwednClustering",
    "SwednClusteringP2P",
    "SwednClusteringS2S",
}


def _remove_swedn_tasks(tasks: Iterable[AbsTask]) -> MTEBTasks:
    return MTEBTasks(t for t in tasks if t.metadata.name not in _swedn_tasks)


SEB_v1_1 = Benchmark(
    name="MTEB(Scandinavian, v1.1)",
    version="v1.1",
    aliases=["MTEB(Scandinavian)", "SEB"],
    display_name="Scandinavian",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/dk.svg",
    language_view=["dan-Latn", "swe-Latn", "nno-Latn", "nob-Latn"],
    tasks=MTEBTasks(
        t
        for t in _remove_swedn_tasks(SEB.tasks)
        # low quality, see the v1.1 description
        if t.metadata.name != "TwitterHjerneRetrieval"
    ),
    description="Scandinavian text embedding quality covering Danish, Swedish, Norwegian Bokmål, and Nynorsk and spanning classification, clustering, retrieval as well as bitext  tasks across dialects or written forms. Compared to v1, v1.1 removes the SweDN tasks (SwednRetrieval, SwednClusteringP2P, SwednClusteringS2S) following a takedown request from the rights holder, and TwitterHjerneRetrieval due to low quality.",
    reference="https://kennethenevoldsen.github.io/scandinavian-embedding-benchmark/",
    citation=r"""
@article{enevoldsen_scandinavian_2024,
  author = {Enevoldsen, Kenneth and Kardos, Márton and Muennighoff, Niklas and Nielbo, Kristoffer},
  language = {en},
  month = feb,
  shorttitle = {The {Scandinavian} {Embedding} {Benchmarks}},
  title = {The {Scandinavian} {Embedding} {Benchmarks}: {Comprehensive} {Assessment} of {Multilingual} and {Monolingual} {Text} {Embedding}},
  url = {https://openreview.net/forum?id=pJl_i7HIA72},
  urldate = {2024-04-12},
  year = {2024},
}
""",
    contacts=["KennethEnevoldsen", "x-tabdeveloping", "Samoed"],
)

CoIR = Benchmark(
    name="CoIR",
    display_name="Code Information Retrieval",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-tech-electronics.svg",
    tasks=get_tasks(
        tasks=[
            "AppsRetrieval",
            "CodeFeedbackMT",
            "CodeFeedbackST",
            "CodeSearchNetCCRetrieval",
            "CodeTransOceanContest",
            "CodeTransOceanDL",
            "CosQA",
            "COIRCodeSearchNetRetrieval",
            "StackOverflowQA",
            "SyntheticText2SQL",
        ]
    ),
    description="Code information retrieval across diverse programming languages and coding tasks, including code search, question answering, and text-to-SQL retrieval.",
    reference="https://github.com/CoIR-team/coir",
    citation=r"""
@inproceedings{li_coir_2025,
  address = {Vienna, Austria},
  author = {Li, Xiangyang and Dong, Kuicai and Lee, Yi Quan and Xia, Wei and Zhang, Hao and Dai, Xinyi and Wang, Yasheng and Tang, Ruiming},
  booktitle = {Proceedings of the 63rd Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2025.acl-long.1072},
  editor = {Che, Wanxiang and Nabende, Joyce and Shutova, Ekaterina and Pilehvar, Mohammad Taher},
  isbn = {979-8-89176-251-0},
  month = {jul},
  pages = {22074--22091},
  publisher = {Association for Computational Linguistics},
  title = {{C}o{IR}: A Comprehensive Benchmark for Code Information Retrieval Models},
  url = {https://aclanthology.org/2025.acl-long.1072/},
  year = {2025},
}
""",
)

RAR_b = Benchmark(
    name="RAR-b",
    display_name="Reasoning as retrieval",
    tasks=get_tasks(
        tasks=[
            "ARCChallenge",
            "AlphaNLI",
            "HellaSwag",
            "WinoGrande",
            "PIQA",
            "SIQA",
            "Quail",
            "SpartQA",
            "TempReasonL1",
            "TempReasonL2Pure",
            "TempReasonL2Fact",
            "TempReasonL2Context",
            "TempReasonL3Pure",
            "TempReasonL3Fact",
            "TempReasonL3Context",
            "RARbCode",
            "RARbMath",
        ]
    ),
    description="Reasoning capabilities of retrieval models, framing commonsense, temporal, and domain-specific reasoning tasks as retrieval problems.",
    reference="https://arxiv.org/abs/2404.06347",
    citation=r"""
@misc{xiao_rar-b_2024,
  archiveprefix = {arXiv},
  author = {Chenghao Xiao and G Thomas Hudson and Noura Al Moubayed},
  eprint = {2404.06347},
  primaryclass = {cs.CL},
  title = {RAR-b: Reasoning as Retrieval Benchmark},
  url = {https://arxiv.org/abs/2404.06347},
  year = {2024},
}
""",
    contacts=["gowitheflow-1998"],
)

MTEB_FRA = Benchmark(
    name="MTEB(fra, v1)",
    version="v1",
    aliases=["MTEB(fra)"],
    display_name="French",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/fr.svg",
    tasks=MTEBTasks(
        get_tasks(
            languages=["fra"],
            tasks=[
                # Classification
                "AmazonReviewsClassification",
                "MasakhaNEWSClassification",
                "MassiveIntentClassification",
                "MassiveScenarioClassification",
                "MTOPDomainClassification",
                "MTOPIntentClassification",
                # Clustering
                "AlloProfClusteringP2P",
                "AlloProfClusteringS2S",
                "HALClusteringS2S",
                "MasakhaNEWSClusteringP2P",
                "MasakhaNEWSClusteringS2S",
                "MLSUMClusteringP2P",
                "MLSUMClusteringS2S",
                # Pair Classification
                "PawsXPairClassification",
                # Reranking
                "AlloprofReranking",
                "SyntecReranking",
                # Retrieval
                "AlloprofRetrieval",
                "BSARDRetrieval",
                "MintakaRetrieval",
                "SyntecRetrieval",
                "XPQARetrieval",
                # STS
                "SICKFr",
                "STSBenchmarkMultilingualSTS",
                "SummEvalFr",
            ],
        )
        + (get_task("STS22", eval_splits=["test"], hf_subsets=["fr"]),)
    ),
    description="French text embedding quality across classification, clustering, pair classification, reranking, retrieval, and semantic similarity, using high-quality native French datasets.",
    reference="https://arxiv.org/abs/2405.20468",
    citation=r"""
@misc{ciancone_mteb-french_2024,
  archiveprefix = {arXiv},
  author = {Mathieu Ciancone and Imene Kerboua and Marion Schaeffer and Wissam Siblini},
  eprint = {2405.20468},
  primaryclass = {cs.CL},
  title = {MTEB-French: Resources for French Sentence Embedding Evaluation and Analysis},
  url = {https://arxiv.org/abs/2405.20468},
  year = {2024},
}
""",
    contacts=["imenelydiaker"],
)

MTEB_DEU = Benchmark(
    name="MTEB(deu, v1)",
    version="v1",
    aliases=["MTEB(deu)"],
    display_name="German",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/de.svg",
    tasks=get_tasks(
        languages=["deu"],
        exclusive_language_filter=True,
        tasks=[
            # Classification
            "AmazonCounterfactualClassification",
            "AmazonReviewsClassification",
            "MTOPDomainClassification",
            "MTOPIntentClassification",
            "MassiveIntentClassification",
            "MassiveScenarioClassification",
            # Clustering
            "BlurbsClusteringP2P",
            "BlurbsClusteringS2S",
            "TenKGnadClusteringP2P",
            "TenKGnadClusteringS2S",
            # Pair Classification
            "FalseFriendsGermanEnglish",
            "PawsXPairClassification",
            # Reranking
            "MIRACLReranking",
            # Retrieval
            "GermanQuAD-Retrieval",
            "GermanDPR",
            "XMarket",
            "GerDaLIR",
            # STS
            "GermanSTSBenchmark",
            "STS22",
        ],
    ),
    description="German text embedding quality across classification, clustering, pair classification, reranking, retrieval, and semantic similarity.",
    reference="https://aclanthology.org/2023.konvens-main.20/",
    citation=r"""
@inproceedings{wehrli_german_2023,
  address = {Ingolstadt, Germany},
  archiveprefix = {arXiv},
  author = {Wehrli, Silvan and Arnrich, Bert and Irrgang, Christopher},
  booktitle = {Proceedings of the 19th Conference on Natural Language Processing ({KONVENS} 2023)},
  editor = {Georges, Munir and Herygers, Aaricia and Friedrich, Annemarie and Roth, Benjamin},
  eprint = {2401.02709},
  month = {sep},
  pages = {187--201},
  publisher = {Association for Computational Lingustics},
  title = {{G}erman Text Embedding Clustering Benchmark},
  url = {https://aclanthology.org/2023.konvens-main.20/},
  year = {2023},
}
""",
    contacts=["slvnwhrl"],
)

MTEB_KOR = Benchmark(
    name="MTEB(kor, v1)",
    version="v1",
    aliases=[],
    display_name="Korean",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/kr.svg",
    tasks=get_tasks(
        languages=["kor"],
        tasks=[
            # @KennethEnevoldsen: We could probably expand this to a more solid benchmark, but for now I have left it as is.
            # Classification
            "KLUE-TC",
            # Reranking
            "MIRACLReranking",
            # Retrieval
            "MIRACLRetrieval",
            "Ko-StrategyQA",
            # STS
            "KLUE-STS",
            "KorSTS",
        ],
    ),
    description="Korean text embedding quality across classification, reranking, retrieval, and semantic similarity.",
    reference=None,
    citation=None,
    superseded_by=["MTEB(kor, v2)"],
)

MTEB_KOR_V2 = Benchmark(
    name="MTEB(kor, v2)",
    version="v2",
    aliases=["MTEB(kor)"],
    display_name="Korean",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/kr.svg",
    tasks=get_tasks(
        languages=["kor"],
        tasks=[
            # Classification
            "KLUE-TC",
            # Clustering
            "SIB200ClusteringS2S",
            "KlueMrcDomainClustering",
            "KlueYnatMrcCategoryClustering",
            # Pair Classification (NLI)
            "KLUE-NLI",
            "KorNLI",
            "PawsXPairClassification",
            # Reranking
            "MIRACLReranking",
            # Retrieval
            "MIRACLRetrieval",
            "Ko-StrategyQA",
            "LawIRKo",
            "SQuADKorV1Retrieval",
            "AutoRAGRetrieval",
            "PublicHealthQA",
            "BelebeleRetrieval",
            "MultiLongDocRetrieval",
            "MrTidyRetrieval",
            # STS
            "KLUE-STS",
            "KorSTS",
            "STS17",
        ],
    ),
    description=(
        "Korean text embedding quality across classification, clustering, pair "
        "classification (NLI), reranking, retrieval, and semantic similarity. "
        "Expanded successor to MTEB(kor, v1): grows the suite from 6 to 20 tasks, "
        "adding clustering (SIB200, KLUE-MRC domain/category), pair classification/NLI "
        "(KLUE-NLI, KorNLI, PawsX), additional retrieval (LawIRKo, SQuAD-Ko, AutoRAG, "
        "PublicHealthQA, Belebele, MultiLongDoc, MrTidy) and STS17, for broader and more "
        "robust coverage of Korean embedding capabilities."
    ),
    reference=None,
    citation=None,
)

MTEB_POL = Benchmark(
    name="MTEB(pol, v1)",
    version="v1",
    aliases=["MTEB(pol)"],
    display_name="Polish",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/pl.svg",
    tasks=MTEBTasks(
        get_tasks(
            languages=["pol"],
            tasks=[
                # Classification
                "AllegroReviews",
                "CBD",
                "MassiveIntentClassification",
                "MassiveScenarioClassification",
                "PolEmo2.0-IN",
                "PolEmo2.0-OUT",
                "PAC",
                # Clustering
                "EightTagsClustering",
                "PlscClusteringS2S",
                "PlscClusteringP2P",
                # Pair Classification
                "CDSC-E",
                "PpcPC",
                "PSC",
                "SICK-E-PL",
                # STS
                "CDSC-R",
                "SICK-R-PL",
            ],
        )
        + (get_task("STS22", eval_splits=["test"], hf_subsets=["pl"]),),
    ),
    description="Polish text embedding quality across classification, clustering, pair classification, retrieval, and semantic similarity, combining adapted community datasets with a novel Polish scientific literature corpus (PLSC).",
    reference="https://aclanthology.org/2026.findings-acl.1773/",
    citation=r"""
@inproceedings{poswiata_pl-mteb_2026,
  address = {San Diego, California, United States},
  author = {Po{\'s}wiata, Rafa{\l} and Dadas, S{\l}awomir and Pere{\l}kiewicz, Micha{\l} Wiktor},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026},
  doi = {10.18653/v1/2026.findings-acl.1773},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-395-1},
  month = {jul},
  pages = {35601--35619},
  publisher = {Association for Computational Linguistics},
  title = {{PL}-{MTEB}: {P}olish Massive Text Embedding Benchmark},
  url = {https://aclanthology.org/2026.findings-acl.1773/},
  year = {2026},
}
""",
    contacts=["rafalposwiata"],
)

MTEB_PT = Benchmark(
    name="MTEB(por, v1)",
    version="v1",
    aliases=["MTEB(por)"],
    display_name="Portuguese",
    icon="https://raw.githubusercontent.com/lipis/flag-icons/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/br.svg",
    tasks=MTEBTasks(
        get_tasks(
            languages=["por"],
            tasks=[
                # STS (3)
                "Assin2STS",
                "SICK-BR-STS",
                "STSBenchmarkMultilingualSTS",
                # Classification (3)
                "MassiveIntentClassification",
                "BrazilianToxicTweetsClassification",
                "HateSpeechPortugueseClassification",
                # Reranking (3)
                "MultiLongDocReranking",
                "WikipediaRerankingMultilingual",
                "XGlueWPRReranking",
                # Retrieval (1)
                "MultiLongDocRetrieval",
                "WikipediaRetrievalMultilingual",
            ],
        )
        # Classification (2)
        + (
            get_task(
                "MultiHateClassification", eval_splits=["test"], hf_subsets=["por"]
            ),
        )
        + (
            get_task(
                "TweetSentimentClassification",
                eval_splits=["test"],
                hf_subsets=["portuguese"],
            ),
        )
        # Retrieval (1)
        + (get_task("WebFAQRetrieval", eval_splits=["test"], hf_subsets=["por"]),)
    ),
    description="Portuguese text embedding quality benchmark across semantic text similarity, classification, reranking and retrieval.",
    reference=None,
    citation=r"""
@inbook{okamura_multilingual_2026,
  author = {Okamura, Lucas Hideki Takeuchi and Alcoforado, Alexandre and Costa, Anna Helena Reali},
  booktitle = {Intelligent Systems},
  doi = {10.1007/978-3-032-39892-5_33},
  isbn = {9783032398925},
  issn = {1611-3349},
  month = {Oct},
  pages = {501–516},
  publisher = {Springer Nature Switzerland},
  title = {Beyond Multilingual Averages: MTEB-PT, a Benchmark for Portuguese Sentence Encoders},
  url = {https://doi.org/10.1007/978-3-032-39892-5_33},
  year = {2026},
}
""",
    contacts=["Lucas-Okamura"],
)

MTEB_SLK = Benchmark(
    name="MTEB(slk, v1)",
    version="v1",
    aliases=["MTEB(slk)"],
    display_name="Slovak",
    icon="https://github.com/lipis/flag-icons/raw/59d15a43b2e643fc94e519904d148c616dec20e7/flags/4x3/sk.svg",
    tasks=MTEBTasks(
        get_tasks(
            languages=["slk"],
            tasks=[
                # Retrieval
                "BelebeleRetrieval",
                "SlovakSumRetrieval",
                "SMESumRetrieval",
                "SKQuadRetrieval",
                "WebFAQRetrieval",
                # STS
                "SlovakSTS",
                "SlovakSumSTS",
                # Pair Classification
                "SlovakNLI",
                "SlovakRTE",
                "DemagogSKNLI",
                # Classification
                "SlovakHateSpeechClassification.v2",
                "SlovakMovieReviewSentimentClassification.v2",
                "SIB200Classification",
                "MultilingualSentimentClassification",
                "SlovakParlaSentClassification",
                "MultiEupSlovakPartyClassification",
                "MultiEupSlovakGenderClassification",
                # Reranking
                "SkQuadReranking",
                "SlovakPharmacyDrMaxReranking",
                "SlovakPharmacyMojaLekarenReranking",
                # Clustering
                "SIB200ClusteringS2S",
                "PravdaSKTagClustering",
                "PravdaSKURLClustering",
                "SlovakSumURLClustering",
                "SMESumCategoryClustering",
                # BitextMining
                "OpusSlovakEnglishBitextMining",
                "Tatoeba",
            ],
        )
        + (
            get_task(
                "FloresBitextMining",
                hf_subsets=["eng_Latn-slk_Latn", "ces_Latn-slk_Latn"],
            ),
        )
        + (
            get_task(
                "NTREXBitextMining",
                hf_subsets=["eng_Latn-slk_Latn", "ces_Latn-slk_Latn"],
            ),
        )
        + (get_task("WebFAQBitextMiningQuestions", hf_subsets=["eng-slk", "ces-slk"]),)
        + (get_task("WebFAQBitextMiningQAs", hf_subsets=["eng-slk", "ces-slk"]),)
    ),
    description="""Slovak Massive Text Embedding Benchmark (SkMTEB), the first comprehensive benchmark for text embeddings in Slovak, a low-resource West Slavic language. SkMTEB consists of 31 tasks across 7 task types, with tasks adapted from both existing and novel resources.""",
    reference="https://aclanthology.org/2026.acl-long.2114/",
    citation=r"""
@inproceedings{suppa_skmteb_2026,
  address = {San Diego, California, United States},
  author = {Suppa, Marek and Ridzik, Andrej and Hl{\'a}dek, Daniel and K{\v{n}}a{\v{z}}ekov{\'a}, Nat{\'a}lia and Ondrejov{\'a}, Vikt{\'o}ria},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2026.acl-long.2114},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-390-6},
  month = {jul},
  pages = {45597--45628},
  publisher = {Association for Computational Linguistics},
  title = {{S}k{MTEB}: {S}lovak Massive Text Embedding Benchmark and Model Adaptation},
  url = {https://aclanthology.org/2026.acl-long.2114/},
  year = {2026},
}
""",
    contacts=["andrejridzik", "hladek", "mrshu"],
)

MTEB_SPA = Benchmark(
    name="MTEB(spa, v1)",
    version="v1",
    aliases=["MTEB(spa)"],
    display_name="Spanish",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/es.svg",
    tasks=MTEBTasks(
        get_tasks(
            languages=["spa"],
            tasks=[
                # Classification
                "SpanishNewsClassification.v2",
                "SpanishSentimentClassification.v2",
                # Clustering
                "MLSUMClusteringP2P",
                "MLSUMClusteringS2S",
                # Pair Classification
                "PawsXPairClassification",
                "XNLI",
                # Reranking
                "MIRACLReranking",
                # Retrieval
                "MIRACLRetrievalHardNegatives.v2",
                "MintakaRetrieval",
                "SpanishPassageRetrievalS2P",
                "SpanishPassageRetrievalS2S",
                "XPQARetrieval",
                # STS
                "STSES",
                "STSBenchmarkMultilingualSTS",
                "STS17",
            ],
        )
        + (get_task("STS22", eval_splits=["test"], hf_subsets=["es"]),)
    ),
    description="Spanish text embedding quality across classification, clustering, pair classification, reranking, retrieval, and semantic similarity. For discussion on benchmark construction, see the [original submission](https://github.com/embeddings-benchmark/mteb/pull/4053).",
    reference=None,
    citation=None,
    contacts=["Clemente-H"],
)

MTEB_code = Benchmark(
    name="MTEB(Code, v1)",
    version="v1",
    aliases=["MTEB(code)"],
    display_name="Code",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-tech-electronics.svg",
    tasks=get_tasks(
        tasks=[
            # Retrieval
            "AppsRetrieval",
            "CodeEditSearchRetrieval",
            "CodeFeedbackMT",
            "CodeFeedbackST",
            "CodeSearchNetCCRetrieval",
            "CodeSearchNetRetrieval",
            "CodeTransOceanContest",
            "CodeTransOceanDL",
            "CosQA",
            "COIRCodeSearchNetRetrieval",
            "StackOverflowQA",
            "SyntheticText2SQL",
        ],
    ),
    description="Code retrieval quality across a wide range of popular programming languages, covering code search, text-to-SQL, and code feedback tasks.",
    reference=None,
    citation=MMTEB_CITATION,
)

mteb_multilingual_tasks = get_tasks(
    tasks=[
        "BornholmBitextMining",
        "BibleNLPBitextMining",
        "BUCC.v2",
        "DiaBlaBitextMining",
        "FloresBitextMining",
        "IN22GenBitextMining",
        "IndicGenBenchFloresBitextMining",
        "NollySentiBitextMining",
        "NorwegianCourtsBitextMining",
        "NTREXBitextMining",
        "NusaTranslationBitextMining",
        "NusaXBitextMining",
        "Tatoeba",
        "BulgarianStoreReviewSentimentClassfication",
        "CzechProductReviewSentimentClassification",
        "GreekLegalCodeClassification",
        "DBpediaClassification",
        "FinancialPhrasebankClassification",
        "PoemSentimentClassification",
        "ToxicConversationsClassification",
        "TweetTopicSingleClassification",
        "EstonianValenceClassification",
        "FilipinoShopeeReviewsClassification",
        "GujaratiNewsClassification",
        "SentimentAnalysisHindi",
        "IndonesianIdClickbaitClassification",
        "ItaCaseholdClassification",
        "KorSarcasmClassification",
        "KurdishSentimentClassification",
        "MacedonianTweetSentimentClassification",
        "AfriSentiClassification",
        "AmazonCounterfactualClassification",
        "CataloniaTweetClassification",
        "CyrillicTurkicLangClassification",
        "IndicLangClassification",
        "MasakhaNEWSClassification",
        "MassiveIntentClassification",
        "MultiHateClassification",
        "NordicLangClassification",
        "NusaParagraphEmotionClassification",
        "NusaX-senti",
        "ScalaClassification",
        "SwissJudgementClassification",
        "NepaliNewsClassification",
        "OdiaNewsClassification",
        "PunjabiNewsClassification",
        "PolEmo2.0-OUT",
        "PAC",
        "SinhalaNewsClassification",
        "CSFDSKMovieReviewSentimentClassification",
        "SiswatiNewsClassification",
        "SlovakMovieReviewSentimentClassification",
        "SwahiliNewsClassification",
        "DalajClassification",
        "TswanaNewsClassification",
        "IsiZuluNewsClassification",
        "WikiCitiesClustering",
        "MasakhaNEWSClusteringS2S",
        "RomaniBibleClustering",
        "ArXivHierarchicalClusteringP2P",
        "ArXivHierarchicalClusteringS2S",
        "BigPatentClustering.v2",
        "BiorxivClusteringP2P.v2",
        "MedrxivClusteringP2P.v2",
        "StackExchangeClustering.v2",
        "AlloProfClusteringS2S.v2",
        "HALClusteringS2S.v2",
        "SIB200ClusteringS2S",
        "WikiClusteringP2P.v2",
        "PlscClusteringP2P.v2",
        "SwednClusteringP2P",
        "CLSClusteringP2P.v2",
        "StackOverflowQA",
        "TwitterHjerneRetrieval",
        "AILAStatutes",
        "ArguAna",
        "HagridRetrieval",
        "LegalBenchCorporateLobbying",
        "LEMBPasskeyRetrieval",
        "SCIDOCS",
        "SpartQA",
        "TempReasonL1",
        "TRECCOVID",
        "WinoGrande",
        "BelebeleRetrieval",
        "MLQARetrieval",
        "StatcanDialogueDatasetRetrieval",
        "WikipediaRetrievalMultilingual",
        "CovidRetrieval",
        "Core17InstructionRetrieval",
        "News21InstructionRetrieval",
        "Robust04InstructionRetrieval",
        "KorHateSpeechMLClassification",
        "MalteseNewsClassification",
        "MultiEURLEXMultilabelClassification",
        "BrazilianToxicTweetsClassification",
        "CEDRClassification",
        "CTKFactsNLI",
        "SprintDuplicateQuestions",
        "TwitterURLCorpus",
        "ArmenianParaphrasePC",
        "indonli",
        "OpusparcusPC",
        "PawsXPairClassification",
        "RTE3",
        "XNLI",
        "PpcPC",
        "TERRa",
        "WebLINXCandidatesReranking",
        "AlloprofReranking",
        "VoyageMMarcoReranking",
        "WikipediaRerankingMultilingual",
        "RuBQReranking",
        "T2Reranking",
        "GermanSTSBenchmark",
        "SICK-R",
        "STS12",
        "STS13",
        "STS14",
        "STS15",
        "STSBenchmark",
        "FaroeseSTS",
        "FinParaSTS",
        "JSICK",
        "IndicCrosslingualSTS",
        "SemRel24STS",
        "STS17",
        "STS22.v2",
        "STSES",
        "STSB",
        "MIRACLRetrievalHardNegatives",
    ],
)

MTEB_multilingual_v1 = Benchmark(
    name="MTEB(Multilingual, v1)",
    version="v1",
    display_name="Multilingual",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-globe.svg",
    tasks=MTEBTasks(
        mteb_multilingual_tasks + get_tasks(tasks=["SNLHierarchicalClusteringP2P"])
    ),
    description="Multilingual text embedding quality across 250+ languages spanning bitext mining, classification, clustering, retrieval, reranking, and semantic similarity. Superseded by MTEB(Multilingual, v2) after SNLHierarchicalClustering was removed from Hugging Face Hub.",
    reference="https://arxiv.org/abs/2502.13595",
    citation=MMTEB_CITATION,
    contacts=["KennethEnevoldsen", "isaac-chung"],
    superseded_by=["MTEB(Multilingual, v2)"],
)

MTEB_multilingual_v2 = Benchmark(
    name="MTEB(Multilingual, v2)",
    version="v2",
    display_name="Multilingual",
    language_view=[
        "eng-Latn",  # English
        "zho-Hans",  # Chinese (Simplified)
        "hin-Deva",  # Hindi
        "spa-Latn",  # Spanish
        "fra-Latn",  # French
        "ara-Arab",  # Arabic
        "ben-Beng",  # Bengali
        "rus-Cyrl",  # Russian
        "por-Latn",  # Portuguese
        "urd-Arab",  # Urdu
        "ind-Latn",  # Indonesian
        "deu-Latn",  # German
        "jpn-Jpan",  # Japanese
        "swa-Latn",  # Swahili
        "mar-Deva",  # Marathi
        "tel-Telu",  # Telugu
        "tur-Latn",  # Turkish
        "tam-Taml",  # Tamil
        "vie-Latn",  # Vietnamese
        "kor-Hang",  # Korean
    ],
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-globe.svg",
    tasks=mteb_multilingual_tasks,
    description="MMTEB measures multilingual text embedding quality across 250+ languages spanning classification, clustering, retrieval semantic similarity and more, driven by curated community contributions.",
    reference="https://arxiv.org/abs/2502.13595",
    citation=MMTEB_CITATION,
    contacts=["KennethEnevoldsen", "isaac-chung"],
    benchmark_hf_repo="mteb/MMTEB-Multilingual-v2",
    superseded_by=["MTEB(Multilingual, v2.1)"],
)

# Tasks removed in MTEB(Multilingual, v2.1) and MTEB(Europe, v1.1), see
# https://github.com/embeddings-benchmark/mteb/issues/5416
_v2_1_removed_tasks = {
    # reasoning instead of retrieval: the answer follows from the query, and the corpus is a set of candidate answers
    "TempReasonL1",
    "SpartQA",
    "WinoGrande",
    # candidate pruning for web agents rather than general-purpose reranking
    "WebLINXCandidatesReranking",
    # instruction-following retrieval (FollowIR) is more specialized than needed for a general-purpose benchmark
    "Core17InstructionRetrieval",
    "News21InstructionRetrieval",
    "Robust04InstructionRetrieval",
    # linguistic acceptability
    "ScalaClassification",
    "DalajClassification",
    # noisy labels: positives are tweets with sarcasm-related hashtags and negatives random tweets (per the dataset README)
    "KorSarcasmClassification",
}


def _remove_v2_1_tasks(tasks: MTEBTasks) -> MTEBTasks:
    return MTEBTasks(t for t in tasks if t.metadata.name not in _v2_1_removed_tasks)


MTEB_multilingual_v2_1 = Benchmark(
    name="MTEB(Multilingual, v2.1)",
    version="v2.1",
    display_name="Multilingual",
    language_view=MTEB_multilingual_v2.language_view,
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-globe.svg",
    tasks=_remove_v2_1_tasks(mteb_multilingual_tasks),
    description="MMTEB measures multilingual text embedding quality across 250+ languages spanning classification, clustering, retrieval semantic similarity and more, driven by curated community contributions. Compared to v2, v2.1 removes 10 tasks due to concerns about relevance and quality.",
    reference="https://arxiv.org/abs/2502.13595",
    citation=MMTEB_CITATION,
    contacts=["KennethEnevoldsen", "isaac-chung"],
    superseded_by=["MTEB(Multilingual, v2.2)"],
)

MTEB_multilingual_v2_2 = Benchmark(
    name="MTEB(Multilingual, v2.2)",
    version="v2.2",
    aliases=["MTEB(Multilingual)", "MMTEB"],
    display_name="Multilingual",
    language_view=MTEB_multilingual_v2.language_view,
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-globe.svg",
    tasks=_remove_swedn_tasks(_remove_v2_1_tasks(mteb_multilingual_tasks)),
    description="MMTEB measures multilingual text embedding quality across 250+ languages spanning classification, clustering, retrieval semantic similarity and more, driven by curated community contributions. Compared to v2, v2.1 removes 10 tasks due to concerns about relevance and quality, and v2.2 further removes SwednClusteringP2P following a takedown request from the rights holder.",
    reference="https://arxiv.org/abs/2502.13595",
    citation=MMTEB_CITATION,
    contacts=["KennethEnevoldsen", "isaac-chung"],
)

MTEB_JPN = Benchmark(
    name="MTEB(jpn, v1)",
    version="v1",
    aliases=["MTEB(jpn)"],
    display_name="Japanese",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/jp.svg",
    tasks=get_tasks(
        languages=["jpn"],
        tasks=[
            # clustering
            "LivedoorNewsClustering.v2",
            "MewsC16JaClustering",
            # classification
            "AmazonReviewsClassification",
            "AmazonCounterfactualClassification",
            "MassiveIntentClassification",
            "MassiveScenarioClassification",
            # STS
            "JSTS",
            "JSICK",
            # pair classification
            "PawsXPairClassification",
            # retrieval
            "JaqketRetrieval",
            "MrTidyRetrieval",
            "JaGovFaqsRetrieval",
            "NLPJournalTitleAbsRetrieval",
            "NLPJournalAbsIntroRetrieval",
            "NLPJournalTitleIntroRetrieval",
            # reranking
            "ESCIReranking",
        ],
    ),
    description="Japanese text embedding quality across clustering, classification, semantic similarity, pair classification, retrieval, and reranking.",
    reference="https://github.com/sbintuitions/JMTEB",
    citation=None,
)

indic_languages = [
    "asm",
    "awa",
    "ben",
    "bgc",
    "bho",
    "doi",
    "gbm",
    "gom",
    "guj",
    "hin",
    "hne",
    "kan",
    "kas",
    "mai",
    "mal",
    "mar",
    "mni",
    "mup",
    "mwr",
    "nep",
    "npi",
    "ori",
    "ory",
    "pan",
    "raj",
    "san",
    "snd",
    "tam",
    "tel",
    "urd",
]

MTEB_INDIC = Benchmark(
    name="MTEB(Indic, v1)",
    version="v1",
    aliases=["MTEB(Indic)"],
    display_name="Indic",
    language_view="all",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/in.svg",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                # Bitext
                "IN22ConvBitextMining",
                "IN22GenBitextMining",
                # clustering
                "SIB200ClusteringS2S",
                # classification
                "BengaliSentimentAnalysis",
                "GujaratiNewsClassification",
                "HindiDiscourseClassification",
                "SentimentAnalysisHindi",
                "MalayalamNewsClassification",
                "MTOPIntentClassification",
                "MultiHateClassification",
                "TweetSentimentClassification",
                "NepaliNewsClassification",
                "PunjabiNewsClassification",
                "SanskritShlokasClassification",
                "UrduRomanSentimentClassification",
                # pair classification
                "XNLI",
                # retrieval
                "BelebeleRetrieval",
                "XQuADRetrieval",
                # reranking
                "WikipediaRerankingMultilingual",
            ],
            languages=indic_languages,
            exclusive_language_filter=True,
        )
        +
        # STS
        (get_task("IndicCrosslingualSTS"),)
    ),
    description="Text embedding quality across Indic languages spanning bitext mining, classification, clustering, pair classification, retrieval, reranking, and semantic similarity.",
    reference=None,
    citation=MMTEB_CITATION,
    contacts=["KennethEnevoldsen", "isaac-chung"],
)

afri_languages = [
    "aeb",
    "afr",
    "aka",
    "amh",
    "arb",
    "arq",
    "ary",
    "arz",
    "bam",
    "bem",
    "cjk",
    "dik",
    "dyu",
    "eng",
    "ewe",
    "fon",
    "fuv",
    "gaz",
    "hau",
    "ibo",
    "kab",
    "kam",
    "kbp",
    "kea",
    "kik",
    "kin",
    "kmb",
    "knc",
    "kon",
    "lin",
    "lua",
    "lug",
    "luo",
    "mos",
    "nbl",
    "nqo",
    "nso",
    "nus",
    "nya",
    "pcm",
    "plt",
    "por",
    "run",
    "sag",
    "sna",
    "som",
    "sot",
    "ssw",
    "swa",
    "swh",
    "taq",
    "tir",
    "tsn",
    "tso",
    "tum",
    "twi",
    "tzm",
    "umb",
    "ven",
    "wol",
    "xho",
    "yor",
    "zul",
]

afri_languages_lite = [
    "amh",
    "gaz",
    "ibo",
    "yor",
    "hau",
    "swh",
    "kin",
    "xho",
    "zul",
]

MTEB_AFRICA = Benchmark(
    name="MTEB(Africa, v1)",
    version="v1",
    aliases=["AfriMTEB"],
    display_name="African",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-globe.svg",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                # Original tasks
                "SIB200Classification",
                "FloresBitextMining",
                "SIB200ClusteringS2S",
                "NTREXBitextMining",
                "AfriXNLI",
                "EmotionAnalysisPlus",
                "AfriSentiClassification",
                "MasakhaNEWSClassification",
                "AfriHateClassification",
                "KinNewsClassification",
                "InjongoIntent",
                # Additional comprehensive tasks
                # Retrieval tasks
                "BelebeleRetrieval",
                "MIRACLRetrievalHardNegatives",
                "MrTidyRetrieval",
                "XQuADRetrieval",
                "XM3600T2IRetrieval",
                # Additional classification tasks
                "AfriSentiLangClassification",
                "MassiveIntentClassification",
                "MassiveScenarioClassification",
                "NaijaSenti",
                "SouthAfricanLangClassification",
                "SiswatiNewsClassification",
                "SwahiliNewsClassification",
                "TswanaNewsClassification",
                "IsiZuluNewsClassification",
                # Additional bitext mining tasks
                "BibleNLPBitextMining",
                "NollySentiBitextMining",
                "Tatoeba",
                # Additional clustering tasks
                "MasakhaNEWSClusteringP2P",
                "MasakhaNEWSClusteringS2S",
                # Additional other tasks
                "XNLI",
                "MIRACLReranking",
                "SemRel24STS",
            ],
            languages=afri_languages,
            exclusive_language_filter=True,
        )
        + (
            # Keep Africa v1's original SIB200 subsets when switching to v3.
            get_task(
                "SIB200Classification.v3",
                hf_subsets=get_task(
                    "SIB200Classification.v2", languages=afri_languages
                ).hf_subsets,
            ),
            # Its Algerian Arabic subset was mislabeled when v1 was created, so keep the subsets v1 had.
            get_task("MultilingualSentimentClassification", hf_subsets=["bam", "eng"]),
        )
    ),
    description="Text embedding quality across African languages spanning bitext mining, classification, clustering, pair classification, retrieval, reranking, and semantic similarity.",
    reference="https://arxiv.org/abs/2510.23896",
    citation=MMTEB_CITATION,
    contacts=["Kosei1227"],
)

MTEB_AFRICA_LITE = Benchmark(
    name="MTEB(Africa, v1, lite)",
    version="v1",
    aliases=["AfriMTEB-Lite"],
    display_name="African Lite",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-globe.svg",
    tasks=get_tasks(
        tasks=[
            "AfriHateClassification",
            "AfriSentiClassification",
            "MasakhaNEWSClassification",
            "KinNewsClassification",
            "AfriXNLI",
            "EmotionAnalysisPlus",
            "FloresBitextMining",
            "InjongoIntent",
            "NTREXBitextMining",
            "SIB200Classification.v3",
            "SIB200Classification",
            "SIB200ClusteringS2S",
            "BelebeleRetrieval",
        ],
        languages=afri_languages_lite,
        exclusive_language_filter=True,
    ),
    description="Text embedding quality across 9 geographically diverse African languages, covering bitext mining, classification, clustering, pair classification, and retrieval. A computationally lighter subset of MTEB(Africa, v1) designed for faster evaluation.",
    reference="https://arxiv.org/abs/2510.23896",
    citation=MMTEB_CITATION,
    contacts=["Kosei1227"],
)

eu_languages = [
    # official EU languages (56) - we could include the whole economic area e.g. Norway - additionally we could include minority languages (probably a good idea?)
    # germanic
    "dan",
    "eng",
    "deu",
    "nld",
    "swe",
    # romance
    "fra",
    "ita",
    "por",
    "spa",
    "ron",
    # slavic
    "bul",
    "hrv",
    "ces",
    "pol",
    "slk",
    "slv",
    # baltic
    "lav",
    "lit",
    "est",
    # finno-ugric
    "fin",
    "hun",
    # other indo european
    "ell",
    # non-indo european
    "mlt",
    "gle",
    # Schengen Area
    "nno",
    "nob",
    "isl",
    "ron",
    "eus",  # Basque - recognized minority language
    "ron",  # Romanian - recognized minority language
    "rom",  # Romani - recognized minority language
]

_mteb_eu_tasks = get_tasks(
    tasks=[
        "BornholmBitextMining",
        "BibleNLPBitextMining",
        "BUCC.v2",
        "DiaBlaBitextMining",
        "FloresBitextMining",
        "NorwegianCourtsBitextMining",
        "NTREXBitextMining",
        "BulgarianStoreReviewSentimentClassfication",
        "CzechProductReviewSentimentClassification",
        "GreekLegalCodeClassification",
        "DBpediaClassification",
        "FinancialPhrasebankClassification",
        "PoemSentimentClassification",
        "ToxicChatClassification",
        "ToxicConversationsClassification",
        "EstonianValenceClassification",
        "ItaCaseholdClassification",
        "AmazonCounterfactualClassification",
        "MassiveScenarioClassification",
        "MultiHateClassification",
        "ScalaClassification",
        "SwissJudgementClassification",
        "TweetSentimentClassification",
        "CBD",
        "PolEmo2.0-OUT",
        "CSFDSKMovieReviewSentimentClassification",
        "DalajClassification",
        "WikiCitiesClustering",
        "RomaniBibleClustering",
        "BigPatentClustering.v2",
        "BiorxivClusteringP2P.v2",
        "AlloProfClusteringS2S.v2",
        "HALClusteringS2S.v2",
        "SIB200ClusteringS2S",
        "WikiClusteringP2P.v2",
        "StackOverflowQA",
        "TwitterHjerneRetrieval",
        "LegalQuAD",
        "ArguAna",
        "HagridRetrieval",
        "LegalBenchCorporateLobbying",
        "LEMBPasskeyRetrieval",
        "SCIDOCS",
        "SpartQA",
        "TempReasonL1",
        "WinoGrande",
        "AlloprofRetrieval",
        "BelebeleRetrieval",
        "StatcanDialogueDatasetRetrieval",
        "WikipediaRetrievalMultilingual",
        "Core17InstructionRetrieval",
        "News21InstructionRetrieval",
        "Robust04InstructionRetrieval",
        "MalteseNewsClassification",
        "MultiEURLEXMultilabelClassification",
        "CTKFactsNLI",
        "SprintDuplicateQuestions",
        "OpusparcusPC",
        "RTE3",
        "XNLI",
        "PSC",
        "WebLINXCandidatesReranking",
        "AlloprofReranking",
        "WikipediaRerankingMultilingual",
        "SICK-R",
        "STS12",
        "STS14",
        "STS15",
        "STSBenchmark",
        "FinParaSTS",
        "STS17",
        "SICK-R-PL",
        "STSES",
    ],
    languages=eu_languages,
    exclusive_language_filter=True,
)

MTEB_EU = Benchmark(
    name="MTEB(Europe, v1)",
    version="v1",
    display_name="European",
    language_view="all",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/eu.svg",
    tasks=_mteb_eu_tasks,
    description="Text embedding quality across European languages spanning bitext mining, classification, clustering, pair classification, retrieval, reranking, and semantic similarity.",
    reference=None,
    citation=MMTEB_CITATION,
    contacts=["KennethEnevoldsen", "isaac-chung"],
    superseded_by=["MTEB(Europe, v1.1)"],
)

MTEB_EU_v1_1 = Benchmark(
    name="MTEB(Europe, v1.1)",
    version="v1.1",
    aliases=["MTEB(Europe)"],
    display_name="European",
    language_view="all",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/eu.svg",
    tasks=_remove_v2_1_tasks(_mteb_eu_tasks),
    description="Text embedding quality across European languages spanning bitext mining, classification, clustering, pair classification, retrieval, reranking, and semantic similarity. Compared to v1, v1.1 removes TempReasonL1, SpartQA, and WinoGrande (reasoning rather than retrieval), WebLINXCandidatesReranking (specialized web-agent reranking), the instruction-retrieval (FollowIR) tasks Core17InstructionRetrieval, News21InstructionRetrieval, and Robust04InstructionRetrieval, and the linguistic acceptability tasks ScalaClassification and DalajClassification.",
    reference=None,
    citation=MMTEB_CITATION,
    contacts=["KennethEnevoldsen", "isaac-chung"],
)

_LONG_EMBED_LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def _long_embed_length_group(n: int) -> CustomGroup:
    split = f"test_{n}"
    label = f"{n // 1024}K" if n >= 1024 else str(n)
    return CustomGroup(
        label=label,
        tasks=[
            get_task("LEMBNeedleRetrieval", eval_splits=[split]),
            get_task("LEMBPasskeyRetrieval", eval_splits=[split]),
        ],
        description=f"Needle- and passkey-retrieval accuracy at a {n}-token context length.",
    )


LONG_EMBED = Benchmark(
    name="LongEmbed",
    display_name="Long-context Retrieval",
    tasks=get_tasks(
        tasks=[
            "LEMBNarrativeQARetrieval",
            "LEMBNeedleRetrieval",
            "LEMBPasskeyRetrieval",
            "LEMBQMSumRetrieval",
            "LEMBSummScreenFDRetrieval",
            "LEMBWikimQARetrieval",
        ],
    ),
    description="Long-context retrieval quality across synthetic and real-world tasks featuring documents of varying length with dispersed target information.",
    reference="https://aclanthology.org/2024.emnlp-main.47/",
    citation=r"""
@inproceedings{zhu_longembed_2024,
  address = {Miami, Florida, USA},
  author = {Zhu, Dawei and Wang, Liang and Yang, Nan and Song, Yifan and Wu, Wenhao and Wei, Furu and Li, Sujian},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/v1/2024.emnlp-main.47},
  editor = {Al-Onaizan, Yaser and Bansal, Mohit and Chen, Yun-Nung},
  month = {nov},
  pages = {802--816},
  publisher = {Association for Computational Linguistics},
  title = {{L}ong{E}mbed: Extending Embedding Models for Long Context Retrieval},
  url = {https://aclanthology.org/2024.emnlp-main.47/},
  year = {2024},
}
""",
    aggregations=(
        BenchmarkAggregation.MEAN_TASK,
        BenchmarkAggregation.MEAN_TASK_TYPE,
        BenchmarkAggregation.TASK_TYPES,
        CustomGrouping(
            name="Context Length",
            groups=tuple(_long_embed_length_group(n) for n in _LONG_EMBED_LENGTHS),
        ),
    ),
)

LMEB = Benchmark(
    name="LMEB",
    display_name="Long-Horizon Memory",
    tasks=get_tasks(
        tasks=[
            "EPBench",
            "KnowMeBench",
            "LoCoMo",
            "LongMemEval",
            "REALTALK",
            "TMD",
            "MemBench",
            "ConvoMem",
            "QASPER",
            "NovelQA",
            "PeerQA",
            "CovidQA",
            "ESGReports",
            "LMEBMLDR",
            "LooGLE",
            "LMEB_SciFact",
            "Gorilla",
            "ToolBench",
            "ReMe",
            "ProceduralMemBench",
            "MemGovern",
            "DeepPlanning",
        ]
    ),
    description="Long-horizon memory retrieval quality across episodic, dialogue, semantic, and procedural retrieval tasks, measuring how well embedding models retrieve evidence in long-term memory scenarios.",
    reference="https://arxiv.org/abs/2603.12572",
    citation=r"""
@misc{zhao_lmeb_2026,
  archiveprefix = {arXiv},
  author = {Zhao, Xinping and Hu, Xinshuo and Xu, Jiaxin and Tang, Danyu and Zhang, Xin and Zhou, Mengjia and Zhong, Yan and Zhou, Yao and Shan, Zifei and Zhang, Meishan and Hu, Baotian and Zhang, Min},
  eprint = {2603.12572},
  primaryclass = {cs.CL},
  title = {LMEB: Long-horizon Memory Embedding Benchmark},
  url = {https://arxiv.org/abs/2603.12572},
  year = {2026},
}
""",
    aggregations=(
        BenchmarkAggregation.MEAN_TASK,
        CustomGrouping(
            name="Memory Type",
            groups=(
                CustomGroup(
                    label="Episodic",
                    tasks=get_tasks(["EPBench", "KnowMeBench"]),
                    description="Episodic memory retrieval aims to recall past events "
                    "grounded in temporal cues, entities, contents, and spatial context.",
                ),
                CustomGroup(
                    label="Dialogue",
                    tasks=get_tasks(
                        [
                            "LoCoMo",
                            "LongMemEval",
                            "REALTALK",
                            "TMD",
                            "MemBench",
                            "ConvoMem",
                        ]
                    ),
                    description="Dialogue memory retrieval aims to maintain context "
                    "across multi-turn interactions by recalling relevant dialogue "
                    "history and user preference.",
                ),
                CustomGroup(
                    label="Semantic",
                    tasks=get_tasks(
                        [
                            "QASPER",
                            "NovelQA",
                            "PeerQA",
                            "CovidQA",
                            "ESGReports",
                            "LMEBMLDR",
                            "LooGLE",
                            "LMEB_SciFact",
                        ]
                    ),
                    description="Semantic memory retrieval focuses on recalling general "
                    "knowledge and concepts that are largely independent of time or "
                    "specific context.",
                ),
                CustomGroup(
                    label="Procedural",
                    tasks=get_tasks(
                        [
                            "Gorilla",
                            "ToolBench",
                            "ReMe",
                            "ProceduralMemBench",
                            "MemGovern",
                            "DeepPlanning",
                        ]
                    ),
                    description="Procedural memory retrieval focuses on recalling "
                    "learned skills, action patterns, and structured procedures that "
                    "guide task execution and multi-step reasoning.",
                ),
            ),
        ),
    ),
)

BRIGHT = Benchmark(
    name="BRIGHT",
    display_name="Reasoning Retrieval",
    tasks=get_tasks(tasks=["BrightRetrieval"], eval_splits=["standard"]),
    description="Reasoning-intensive retrieval quality across real-world queries spanning diverse domains including economics, psychology, mathematics, and coding, drawn from naturally occurring and carefully curated human data.",
    reference="https://brightbenchmark.github.io/",
    citation=r"""
@inproceedings{su_bright_2025,
  archiveprefix = {arXiv},
  author = {Hongjin SU and Howard Yen and Mengzhou Xia and Weijia Shi and Niklas Muennighoff and Han-yu Wang and Liu Haisu and Quan Shi and Zachary S Siegel and Michael Tang and Ruoxi Sun and Jinsung Yoon and Sercan O Arik and Danqi Chen and Tao Yu},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  eprint = {2407.12883},
  title = {{BRIGHT}: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval},
  url = {https://openreview.net/forum?id=ykuc5q381b},
  year = {2025},
}
""",
    superseded_by=["BRIGHT(v1.1)"],
)

BRIGHT_LONG = Benchmark(
    name="BRIGHT (long)",
    aliases=["BRIGHT(long)"],
    tasks=MTEBTasks(
        (
            get_task(
                "BrightLongRetrieval",
            ),
        )
    ),
    description="Reasoning-intensive retrieval quality across real-world queries spanning diverse domains, filtered to longer documents to stress-test models on extended contexts.",
    reference="https://brightbenchmark.github.io/",
    citation=r"""
@inproceedings{su_bright_2025,
  archiveprefix = {arXiv},
  author = {Hongjin SU and Howard Yen and Mengzhou Xia and Weijia Shi and Niklas Muennighoff and Han-yu Wang and Liu Haisu and Quan Shi and Zachary S Siegel and Michael Tang and Ruoxi Sun and Jinsung Yoon and Sercan O Arik and Danqi Chen and Tao Yu},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  eprint = {2407.12883},
  title = {{BRIGHT}: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval},
  url = {https://openreview.net/forum?id=ykuc5q381b},
  year = {2025},
}
""",
    superseded_by=["BRIGHT(v1.1)"],
)

_BRIGHT_SHORT_TASKS = [
    "BrightBiologyRetrieval",
    "BrightEarthScienceRetrieval",
    "BrightEconomicsRetrieval",
    "BrightPsychologyRetrieval",
    "BrightRoboticsRetrieval",
    "BrightStackoverflowRetrieval",
    "BrightSustainableLivingRetrieval",
    "BrightPonyRetrieval",
    "BrightLeetcodeRetrieval",
    "BrightAopsRetrieval",
    "BrightTheoremQATheoremsRetrieval",
    "BrightTheoremQAQuestionsRetrieval",
]
_BRIGHT_LONG_TASKS = [
    "BrightBiologyLongRetrieval",
    "BrightEarthScienceLongRetrieval",
    "BrightEconomicsLongRetrieval",
    "BrightPsychologyLongRetrieval",
    "BrightRoboticsLongRetrieval",
    "BrightStackoverflowLongRetrieval",
    "BrightSustainableLivingLongRetrieval",
    "BrightPonyLongRetrieval",
]

BRIGHT_V1_1 = Benchmark(
    name="BRIGHT(v1.1)",
    version="v1.1",
    display_name="Reasoning Retrieval",
    tasks=get_tasks(tasks=[*_BRIGHT_SHORT_TASKS, *_BRIGHT_LONG_TASKS]),
    description="Reasoning-intensive retrieval quality across real-world queries spanning diverse domains including economics, psychology, mathematics, and coding. v1.1 restructures tasks into separate datasets and adds per-task prompts.",
    reference="https://brightbenchmark.github.io/",
    citation=r"""
@inproceedings{su_bright_2025,
  archiveprefix = {arXiv},
  author = {Hongjin SU and Howard Yen and Mengzhou Xia and Weijia Shi and Niklas Muennighoff and Han-yu Wang and Liu Haisu and Quan Shi and Zachary S Siegel and Michael Tang and Ruoxi Sun and Jinsung Yoon and Sercan O Arik and Danqi Chen and Tao Yu},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  eprint = {2407.12883},
  title = {{BRIGHT}: A Realistic and Challenging Benchmark for Reasoning-Intensive Retrieval},
  url = {https://openreview.net/forum?id=ykuc5q381b},
  year = {2025},
}
""",
    benchmark_hf_repo="mteb/BRIGHT",
    aggregations=(
        BenchmarkAggregation.MEAN_TASK,
        CustomGrouping(
            name="Document Length",
            groups=(
                CustomGroup(
                    label="Short",
                    tasks=get_tasks(_BRIGHT_SHORT_TASKS),
                    description="Standard-length BRIGHT documents.",
                ),
                CustomGroup(
                    label="Long",
                    tasks=get_tasks(_BRIGHT_LONG_TASKS),
                    description="Documents filtered to longer context lengths, stress-testing retrieval over extended documents.",
                ),
            ),
        ),
    ),
)


CODE_RAG = Benchmark(
    name="CodeRAG",
    tasks=get_tasks(
        tasks=[
            "CodeRAGLibraryDocumentationSolutions",
            "CodeRAGOnlineTutorials",
            "CodeRAGProgrammingSolutions",
            "CodeRAGStackoverflowPosts",
        ],
    ),
    description="Code retrieval quality for retrieval-augmented generation, covering programming solutions, online tutorials, library documentation, and Stack Overflow posts.",
    reference="https://aclanthology.org/2025.findings-naacl.176/",
    citation=r"""
@inproceedings{wang_coderag-bench_2025,
  address = {Albuquerque, New Mexico},
  author = {Wang, Zora Zhiruo and Asai, Akari and Yu, Xinyan Velocity and Xu, Frank F. and Xie, Yiqing and Neubig, Graham and Fried, Daniel},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {NAACL} 2025},
  doi = {10.18653/v1/2025.findings-naacl.176},
  editor = {Chiruzzo, Luis and Ritter, Alan and Wang, Lu},
  isbn = {979-8-89176-195-7},
  month = {apr},
  pages = {3199--3214},
  publisher = {Association for Computational Linguistics},
  title = {{C}ode{RAG}-Bench: Can Retrieval Augment Code Generation?},
  url = {https://aclanthology.org/2025.findings-naacl.176/},
  year = {2025},
}
""",
)

BEIR = Benchmark(
    name="BEIR",
    display_name="BEIR",
    icon="https://github.com/lipis/flag-icons/raw/refs/heads/main/flags/4x3/us.svg",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                "TRECCOVID",
                "NFCorpus",
                "NQ",
                "HotpotQA",
                "FiQA2018",
                "ArguAna",
                "Touche2020",
                "CQADupstackRetrieval",
                "QuoraRetrieval",
                "DBPedia",
                "SCIDOCS",
                "FEVER",
                "ClimateFEVER",
                "SciFact",
            ],
        )
        + get_tasks(tasks=["MSMARCO"], languages=["eng"], eval_splits=["dev"])
    ),
    description="Zero-shot retrieval quality across a heterogeneous set of IR tasks and domains, providing a common framework for comparing NLP-based retrieval models.",
    reference="https://arxiv.org/abs/2104.08663",
    citation=r"""
@inproceedings{thakur_beir_2021,
  archiveprefix = {arXiv},
  author = {Nandan Thakur and Nils Reimers and Andreas R{\"u}ckl{\'e} and Abhishek Srivastava and Iryna Gurevych},
  booktitle = {Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 2)},
  eprint = {2104.08663},
  title = {{BEIR}: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models},
  url = {https://openreview.net/forum?id=wCu6T5xFjeJ},
  year = {2021},
}
""",
)

NANOBEIR = Benchmark(
    name="NanoBEIR",
    tasks=get_tasks(
        tasks=[
            "NanoArguAnaRetrieval",
            "NanoClimateFeverRetrieval",
            "NanoDBPediaRetrieval",
            "NanoFEVERRetrieval",
            "NanoFiQA2018Retrieval",
            "NanoHotpotQARetrieval",
            "NanoMSMARCORetrieval",
            "NanoNFCorpusRetrieval",
            "NanoNQRetrieval",
            "NanoQuoraRetrieval",
            "NanoSCIDOCSRetrieval",
            "NanoSciFactRetrieval",
            "NanoTouche2020Retrieval",
        ],
    ),
    description="Zero-shot retrieval quality using subsets of the BEIR datasets, designed for faster evaluation with reduced computational cost.",
    reference="https://huggingface.co/collections/zeta-alpha-ai/nanobeir-66e1a0af21dfd93e620cd9f6",
    citation=None,
)

NANOBEIR_EXTENDED = Benchmark(
    name="NanoBEIR-multilingual",
    display_name="Multilingual NanoBEIR",
    tasks=get_tasks(
        tasks=[
            "MultilingualNanoArguAnaRetrieval",
            "MultilingualNanoClimateFeverRetrieval",
            "MultilingualNanoDBPediaRetrieval",
            "MultilingualNanoFEVERRetrieval",
            "MultilingualNanoFiQA2018Retrieval",
            "MultilingualNanoHotpotQARetrieval",
            "MultilingualNanoMSMARCORetrieval",
            "MultilingualNanoNFCorpusRetrieval",
            "MultilingualNanoNQRetrieval",
            "MultilingualNanoQuoraRetrieval",
            "MultilingualNanoSCIDOCSRetrieval",
            "MultilingualNanoSciFactRetrieval",
            "MultilingualNanoTouche2020Retrieval",
        ],
    ),
    description="A translated benchmark targeting zero-shot retrieval quality using translated subsets of the BEIR datasets, designed for faster evaluation during training with reduced computational cost.",
    reference="https://huggingface.co/datasets/LiquidAI/nanobeir-multilingual-extended",
    citation=None,
)


C_MTEB = Benchmark(
    name="MTEB(cmn, v1)",
    version="v1",
    aliases=["MTEB(Chinese)", "CMTEB"],
    display_name="Chinese",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/cn.svg",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                "T2Retrieval",
                "MMarcoRetrieval",
                "DuRetrieval",
                "CovidRetrieval",
                "CmedqaRetrieval",
                "EcomRetrieval",
                "MedicalRetrieval",
                "VideoRetrieval",
                "T2Reranking",
                "MMarcoReranking",
                "CMedQAv1-reranking",
                "CMedQAv2-reranking",
                "Ocnli",
                "Cmnli",
                "CLSClusteringS2S",
                "CLSClusteringP2P",
                "ThuNewsClusteringS2S",
                "ThuNewsClusteringP2P",
                "LCQMC",
                "PAWSX",
                "AFQMC",
                "QBQTC",
                "TNews",
                "IFlyTek",
                "Waimai",
                "OnlineShopping",
                "JDReview",
                "MultilingualSentiment",
            ],
        )
        + get_tasks(
            tasks=[
                "ATEC",
                "BQ",
                "STSB",
            ],
            eval_splits=["test"],
        )
    ),
    description="Chinese text embedding quality across retrieval, reranking, pair classification, clustering, classification, and semantic similarity.",
    reference="https://github.com/FlagOpen/FlagEmbedding/tree/master/research/C_MTEB",
    citation=r"""
@inproceedings{xiao_c-pack_2024,
  author = {Xiao, Shitao and Liu, Zheng and Zhang, Peitian and Muennighoff, Niklas and Lian, Defu and Nie, Jian-Yun},
  booktitle = {Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  collection = {SIGIR 2024},
  doi = {10.1145/3626772.3657878},
  month = {July},
  pages = {641–649},
  publisher = {ACM},
  series = {SIGIR 2024},
  title = {C-Pack: Packed Resources For General Chinese Embeddings},
  url = {https://doi.org/10.1145/3626772.3657878},
  year = {2024},
}
""",
)

FA_MTEB = Benchmark(
    name="MTEB(fas, v1)",
    version="v1",
    aliases=["FaMTEB(fas, beta)"],
    display_name="Persian",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/ir.svg",
    tasks=get_tasks(
        languages=["fas"],
        tasks=[
            # Classification
            "PersianFoodSentimentClassification",
            "SynPerChatbotConvSAClassification",
            "SynPerChatbotConvSAToneChatbotClassification",
            "SynPerChatbotConvSAToneUserClassification",
            "SynPerChatbotSatisfactionLevelClassification",
            "SynPerChatbotRAGToneChatbotClassification",
            "SynPerChatbotRAGToneUserClassification",
            "SynPerChatbotToneChatbotClassification",
            "SynPerChatbotToneUserClassification",
            "SynPerTextToneClassification",
            "SIDClassification",
            "DeepSentiPers",
            "PersianTextEmotion",
            "SentimentDKSF",
            "NLPTwitterAnalysisClassification",
            "DigikalamagClassification",
            "MassiveIntentClassification",
            "MassiveScenarioClassification",
            # Clustering
            "BeytooteClustering",
            "DigikalamagClustering",
            "HamshahriClustring",
            "NLPTwitterAnalysisClustering",
            "SIDClustring",
            # PairClassification
            "FarsTail",
            "CExaPPC",
            "SynPerChatbotRAGFAQPC",
            "FarsiParaphraseDetection",
            "SynPerTextKeywordsPC",
            "SynPerQAPC",
            "ParsinluEntail",
            "ParsinluQueryParaphPC",
            # Reranking
            "MIRACLReranking",
            "WikipediaRerankingMultilingual",
            # Retrieval
            "SynPerQARetrieval",
            "SynPerChatbotTopicsRetrieval",
            "SynPerChatbotRAGTopicsRetrieval",
            "SynPerChatbotRAGFAQRetrieval",
            "PersianWebDocumentRetrieval",
            "WikipediaRetrievalMultilingual",
            "MIRACLRetrieval",
            "ClimateFEVER-Fa",
            "DBPedia-Fa",
            "HotpotQA-Fa",
            "MSMARCO-Fa",
            "NQ-Fa",
            "ArguAna-Fa",
            "CQADupstackRetrieval-Fa",
            "FiQA2018-Fa",
            "NFCorpus-Fa",
            "QuoraRetrieval-Fa",
            "SCIDOCS-Fa",
            "SciFact-Fa",
            "TRECCOVID-Fa",
            "Touche2020-Fa",
            # STS
            "Farsick",
            "SynPerSTS",
            "Query2Query",
            # SummaryRetrieval
            "SAMSumFa",
            "SynPerChatbotSumSRetrieval",
            "SynPerChatbotRAGSumSRetrieval",
        ],
    ),
    description="Persian text embedding quality across classification, clustering, pair classification, reranking, retrieval, semantic similarity, and summarization retrieval.",
    reference="https://aclanthology.org/2025.findings-emnlp.614/",
    citation=r"""
@inproceedings{zinvandi_famteb_2025,
  address = {Suzhou, China},
  author = {Zinvandi, Erfan and Alikhani, Morteza and Sarmadi, Mehran and Pourbahman, Zahra and Arvin, Sepehr and Kazemi, Reza and Amini, Arash},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2025},
  doi = {10.18653/v1/2025.findings-emnlp.614},
  editor = {Christodoulopoulos, Christos and Chakraborty, Tanmoy and Rose, Carolyn and Peng, Violet},
  isbn = {979-8-89176-335-7},
  month = {nov},
  pages = {11441--11468},
  publisher = {Association for Computational Linguistics},
  title = {{F}a{MTEB}: Massive Text Embedding Benchmark in {P}ersian Language},
  url = {https://aclanthology.org/2025.findings-emnlp.614/},
  year = {2025},
}
""",
    contacts=["mehran-sarmadi", "ERfun", "morteza20"],
    superseded_by=["MTEB(fas, v2)"],
)

FA_MTEB_2 = Benchmark(
    name="MTEB(fas, v2)",
    version="v2",
    display_name="Persian",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/ir.svg",
    tasks=get_tasks(
        languages=["fas"],
        tasks=[
            # Classification
            "PersianFoodSentimentClassification",
            "SynPerChatbotConvSAClassification",
            "SynPerChatbotConvSAToneChatbotClassification",
            "SynPerChatbotConvSAToneUserClassification",
            "SynPerChatbotSatisfactionLevelClassification",
            "SynPerTextToneClassification.v3",
            "SIDClassification.v2",
            "DeepSentiPers.v2",
            "PersianTextEmotion.v2",
            "NLPTwitterAnalysisClassification.v2",
            "DigikalamagClassification",
            "MassiveIntentClassification",
            "MassiveScenarioClassification",
            "StyleClassification",
            "PerShopDomainClassification",
            "PerShopIntentClassification",
            # Clustering
            "BeytooteClustering",
            "DigikalamagClustering",
            "HamshahriClustring",
            "NLPTwitterAnalysisClustering",
            "SIDClustring",
            # PairClassification
            "FarsTail",
            "SynPerChatbotRAGFAQPC",
            "FarsiParaphraseDetection",
            "SynPerTextKeywordsPC",
            "SynPerQAPC",
            "ParsinluEntail",
            "ParsinluQueryParaphPC",
            # Reranking
            "MIRACLReranking",
            "WikipediaRerankingMultilingual",
            # Retrieval
            "SynPerQARetrieval",
            "SynPerChatbotRAGFAQRetrieval",
            "PersianWebDocumentRetrieval",
            "WikipediaRetrievalMultilingual",
            "MIRACLRetrievalHardNegatives",
            "HotpotQA-FaHardNegatives",
            "MSMARCO-FaHardNegatives",
            "NQ-FaHardNegatives",
            "ArguAna-Fa.v2",
            "FiQA2018-Fa.v2",
            "QuoraRetrieval-Fa.v2",
            "SCIDOCS-Fa.v2",
            "SciFact-Fa.v2",
            "TRECCOVID-Fa.v2",
            "FEVER-FaHardNegatives",
            "NeuCLIR2023RetrievalHardNegatives",
            "WebFAQRetrieval",
            # STS
            "Farsick",
            "SynPerSTS",
            # SummaryRetrieval
            "SAMSumFa",
            "SynPerChatbotSumSRetrieval",
            "SynPerChatbotRAGSumSRetrieval",
        ],
    ),
    description="Persian text embedding quality across classification, clustering, pair classification, reranking, retrieval, semantic similarity, and summarization retrieval. In v2, large datasets were optimized for accessibility, low-quality datasets were removed, and higher-quality data was added; see the [main PR](https://github.com/embeddings-benchmark/mteb/pull/3157) for details.",
    reference="https://aclanthology.org/2025.findings-emnlp.614/",
    citation=r"""
@inproceedings{zinvandi_famteb_2025,
  address = {Suzhou, China},
  author = {Zinvandi, Erfan and Alikhani, Morteza and Sarmadi, Mehran and Pourbahman, Zahra and Arvin, Sepehr and Kazemi, Reza and Amini, Arash},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {EMNLP} 2025},
  doi = {10.18653/v1/2025.findings-emnlp.614},
  editor = {Christodoulopoulos, Christos and Chakraborty, Tanmoy and Rose, Carolyn and Peng, Violet},
  isbn = {979-8-89176-335-7},
  month = {nov},
  pages = {11441--11468},
  publisher = {Association for Computational Linguistics},
  title = {{F}a{MTEB}: Massive Text Embedding Benchmark in {P}ersian Language},
  url = {https://aclanthology.org/2025.findings-emnlp.614/},
  year = {2025},
}
""",
    contacts=["mehran-sarmadi", "ERfun", "morteza20"],
)

CHEMTEB = Benchmark(
    name="ChemTEB",
    version="v1",
    aliases=["ChemTEB(v1)"],
    display_name="Chemical",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-purge.svg",
    tasks=get_tasks(
        tasks=[
            "PubChemSMILESBitextMining",
            "SDSEyeProtectionClassification",
            "SDSGlovesClassification",
            "WikipediaBioMetChemClassification",
            "WikipediaGreenhouseEnantiopureClassification",
            "WikipediaSolidStateColloidalClassification",
            "WikipediaOrganicInorganicClassification",
            "WikipediaCryobiologySeparationClassification",
            "WikipediaChemistryTopicsClassification",
            "WikipediaTheoreticalAppliedClassification",
            "WikipediaChemFieldsClassification",
            "WikipediaLuminescenceClassification",
            "WikipediaIsotopesFissionClassification",
            "WikipediaSaltsSemiconductorsClassification",
            "WikipediaBiolumNeurochemClassification",
            "WikipediaCrystallographyAnalyticalClassification",
            "WikipediaCompChemSpectroscopyClassification",
            "WikipediaChemEngSpecialtiesClassification",
            "WikipediaChemistryTopicsClustering",
            "WikipediaSpecialtiesInChemistryClustering",
            "PubChemAISentenceParaphrasePC",
            "PubChemSMILESPC",
            "PubChemSynonymPC",
            "PubChemWikiParagraphsPC",
            "PubChemWikiPairClassification",
            "ChemNQRetrieval",
            "ChemHotpotQARetrieval",
        ],
    ),
    description="Chemical domain text embedding quality across bitext mining, classification, clustering, pair classification, and retrieval.",
    reference="https://proceedings.mlr.press/v262/shiraee-kasmaee24a.html",
    citation=r"""
@inproceedings{kasmaee_chemteb_2024,
  archiveprefix = {arXiv},
  author = {Ali Shiraee Kasmaee and Mohammad Khodadad and Mohammad Arshi Saloot and Nick Sherck and Stephen Dokas and Hamidreza Mahyar and Soheila Samiee},
  booktitle = {ENLSP},
  eprint = {2412.00532},
  pages = {512-531},
  title = {ChemTEB: Chemical Text Embedding Benchmark, an Overview of Embedding Models Performance & Efficiency on a Specific Domain},
  url = {https://proceedings.mlr.press/v262/shiraee-kasmaee24a.html},
  year = {2024},
}
""",
)

CHEMTEB_V1_1 = Benchmark(
    name="ChemTEB(v1.1)",
    version="v1.1",
    aliases=["ChemTEB(latest)"],
    display_name="Chemical",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-purge.svg",
    tasks=get_tasks(
        tasks=[
            "PubChemSMILESBitextMining",
            "SDSEyeProtectionClassification",
            "SDSGlovesClassification",
            "WikipediaBioMetChemClassification",
            "WikipediaGreenhouseEnantiopureClassification",
            "WikipediaSolidStateColloidalClassification",
            "WikipediaOrganicInorganicClassification",
            "WikipediaCryobiologySeparationClassification",
            "WikipediaChemistryTopicsClassification",
            "WikipediaTheoreticalAppliedClassification",
            "WikipediaChemFieldsClassification",
            "WikipediaLuminescenceClassification",
            "WikipediaIsotopesFissionClassification",
            "WikipediaSaltsSemiconductorsClassification",
            "WikipediaBiolumNeurochemClassification",
            "WikipediaCrystallographyAnalyticalClassification",
            "WikipediaCompChemSpectroscopyClassification",
            "WikipediaChemEngSpecialtiesClassification",
            "WikipediaChemistryTopicsClustering",
            "WikipediaSpecialtiesInChemistryClustering",
            "PubChemAISentenceParaphrasePC",
            "PubChemSMILESPC",
            "PubChemSynonymPC",
            "PubChemWikiParagraphsPC",
            "PubChemWikiPairClassification",
            "ChemNQRetrieval",
            "ChemHotpotQARetrieval",
            "ChemRxivRetrieval",
        ],
    ),
    description="Chemical domain text embedding quality across bitext mining, classification, clustering, pair classification, and retrieval. v1.1 adds the ChemRxivRetrieval task.",
    reference="https://proceedings.mlr.press/v262/shiraee-kasmaee24a.html",
    citation=r"""
@inproceedings{kasmaee_chemteb_2024,
  archiveprefix = {arXiv},
  author = {Ali Shiraee Kasmaee and Mohammad Khodadad and Mohammad Arshi Saloot and Nick Sherck and Stephen Dokas and Hamidreza Mahyar and Soheila Samiee},
  booktitle = {ENLSP},
  eprint = {2412.00532},
  pages = {512-531},
  title = {ChemTEB: Chemical Text Embedding Benchmark, an Overview of Embedding Models Performance & Efficiency on a Specific Domain},
  url = {https://proceedings.mlr.press/v262/shiraee-kasmaee24a.html},
  year = {2024},
}

@article{kasmaee_chembed_2025,
  author = {Kasmaee, Ali Shiraee and Khodadad, Mohammad and Astaraki, Mahdi and Saloot, Mohammad Arshi and Sherck, Nicholas and Mahyar, Hamidreza and Samiee, Soheila},
  journal = {arXiv preprint arXiv:2508.01643},
  title = {Chembed: Enhancing chemical literature search through domain-specific text embeddings},
  year = {2025},
}
""",
)

BEIR_NL = Benchmark(
    name="BEIR-NL",
    display_name="BEIR-NL",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/nl.svg",
    tasks=get_tasks(
        tasks=[
            "ArguAna-NL",
            "CQADupstack-NL",
            "FEVER-NL",
            "NQ-NL",
            "Touche2020-NL",
            "FiQA2018-NL",
            "Quora-NL",
            "HotpotQA-NL",
            "SCIDOCS-NL",
            "ClimateFEVER-NL",
            "mMARCO-NL",
            "SciFact-NL",
            "DBPedia-NL",
            "NFCorpus-NL",
            "TRECCOVID-NL",
        ],
    ),
    description="Zero-shot retrieval quality in Dutch across the BEIR task suite, created through automated translation of the original English benchmark.",
    reference="https://aclanthology.org/2025.bucc-1.5/",
    contacts=["nikolay-banar"],
    citation=r"""
@inproceedings{lotfi_beir-nl_2025,
  address = {Abu Dhabi, UAE},
  archiveprefix = {arXiv},
  author = {Lotfi, Ehsan and Banar, Nikolay and Daelemans, Walter},
  booktitle = {Proceedings of the 18th Workshop on Building and Using Comparable Corpora ({BUCC})},
  editor = {Sharoff, Serge and Terryn, Ayla Rigouts and Zweigenbaum, Pierre and Rapp, Reinhard},
  eprint = {2412.08329},
  month = {jan},
  pages = {36--45},
  publisher = {Association for Computational Linguistics},
  title = {{BEIR}-{NL}: Zero-shot Information Retrieval Benchmark for the {D}utch Language},
  url = {https://aclanthology.org/2025.bucc-1.5/},
  year = {2025},
}
""",
)

MTEB_NL = Benchmark(
    name="MTEB(nld, v1)",
    version="v1",
    display_name="Dutch",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/nl.svg",
    tasks=MTEBTasks(
        get_tasks(
            languages=["nld"],
            exclusive_language_filter=True,
            tasks=[
                # Classification
                "DutchBookReviewSentimentClassification.v2",
                "MassiveIntentClassification",
                "MassiveScenarioClassification",
                "SIB200Classification",
                "MultiHateClassification",
                "VaccinChatNLClassification",
                "DutchColaClassification",
                "DutchGovernmentBiasClassification",
                "DutchSarcasticHeadlinesClassification",
                "DutchNewsArticlesClassification",
                "OpenTenderClassification",
                "IconclassClassification",
                # # PairClassification
                "SICKNLPairClassification",
                "XLWICNLPairClassification",
                # # MultiLabelClassification
                "CovidDisinformationNLMultiLabelClassification",
                "MultiEURLEXMultilabelClassification",
                "VABBMultiLabelClassification",
                # # Clustering
                "DutchNewsArticlesClusteringS2S",
                "DutchNewsArticlesClusteringP2P",
                "SIB200ClusteringS2S",
                "VABBClusteringS2S",
                "VABBClusteringP2P",
                "OpenTenderClusteringS2S",
                "OpenTenderClusteringP2P",
                "IconclassClusteringS2S",
                # # Reranking
                "WikipediaRerankingMultilingual",
                # # Retrieval
                "ArguAna-NL.v2",
                "SCIDOCS-NL.v2",
                "SciFact-NL.v2",
                "NFCorpus-NL.v2",
                "BelebeleRetrieval",
                "WebFAQRetrieval",
                "DutchNewsArticlesRetrieval",
                "bBSARDNLRetrieval",
                "LegalQANLRetrieval",
                "OpenTenderRetrieval",
                "VABBRetrieval",
                "WikipediaRetrievalMultilingual",
                # # STS
                "SICK-NL-STS",
                "STSBenchmarkMultilingualSTS",
            ],
        )
    ),
    description="Dutch text embedding quality across classification, clustering, pair classification, multilabel classification, reranking, retrieval, and semantic similarity.",
    reference="https://aclanthology.org/2026.findings-acl.1236/",
    contacts=["nikolay-banar"],
    citation=r"""
@inproceedings{banar_mteb-nl_2026,
  address = {San Diego, California, United States},
  author = {Banar, Nikolay and Lotfi, Ehsan and Van Nooten, Jens and Arhiliuc, Cristina and Kliocaite, Marija and Daelemans, Walter},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2026},
  doi = {10.18653/v1/2026.findings-acl.1236},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-395-1},
  month = {jul},
  pages = {24684--24709},
  publisher = {Association for Computational Linguistics},
  title = {{MTEB}-{NL} and {E}5-{NL}: Embedding Benchmark and Models for {D}utch},
  url = {https://aclanthology.org/2026.findings-acl.1236/},
  year = {2026},
}
""",
)

MIEB_common_tasks = [
    # Image Classification
    "Birdsnap",  # fine
    "Caltech101",  # fine
    "CIFAR10",  # coarse
    "CIFAR100",  # fine
    "Country211",  # fine
    "DTD",  # coarse
    "EuroSAT",  # coarse
    "FER2013",  # coarse
    "FGVCAircraft",  # fine
    "Food101Classification",  # fine
    "GTSRB",  # coarse
    "Imagenet1k",  # fine
    "MNIST",  # coarse
    "OxfordFlowersClassification",  # fine
    "OxfordPets",  # fine
    "PatchCamelyon",  # coarse
    "RESISC45",  # fine
    "StanfordCars",  # fine
    "STL10",  # coarse
    "SUN397",  # fine
    "UCF101",  # fine
    # MultiLabelClassification
    "VOC2007",  # coarse
    # Clustering
    "CIFAR10Clustering",
    "CIFAR100Clustering",
    "ImageNetDog15Clustering",
    "ImageNet10Clustering",
    "TinyImageNetClustering",
    # ZeroShotClassification
    "BirdsnapZeroShot",
    "Caltech101ZeroShot",
    "CIFAR10ZeroShot",
    "CIFAR100ZeroShot",
    "CLEVRZeroShot",
    "CLEVRCountZeroShot",
    "Country211ZeroShot",
    "DTDZeroShot",
    "EuroSATZeroShot",
    "FER2013ZeroShot",
    "FGVCAircraftZeroShot",
    "Food101ZeroShot",
    "GTSRBZeroShot",
    "Imagenet1kZeroShot",
    "MNISTZeroShot",
    "OxfordPetsZeroShot",
    "PatchCamelyonZeroShot",
    "RenderedSST2",
    "RESISC45ZeroShot",
    "StanfordCarsZeroShot",
    "STL10ZeroShot",
    "SUN397ZeroShot",
    "UCF101ZeroShot",
    # Any2AnyMultipleChoice
    "BLINKIT2IMultiChoice",
    "BLINKIT2TMultiChoice",
    "CVBenchCount",
    "CVBenchRelation",
    "CVBenchDepth",
    "CVBenchDistance",
    # Compositionality
    "AROCocoOrder",
    "AROFlickrOrder",
    "AROVisualAttribution",
    "AROVisualRelation",
    "SugarCrepe",
    "Winoground",
    "ImageCoDe",
    # VisualSTS
    "STS12VisualSTS",
    "STS13VisualSTS",
    "STS14VisualSTS",
    "STS15VisualSTS",
    "STS16VisualSTS",
    # Any2AnyRetrieval
    "BLINKIT2IRetrieval",
    "BLINKIT2TRetrieval",
    "CIRRIT2IRetrieval",
    "CUB200I2IRetrieval",
    "EDIST2ITRetrieval",
    "Fashion200kI2TRetrieval",
    "Fashion200kT2IRetrieval",
    "FashionIQIT2IRetrieval",
    "Flickr30kI2TRetrieval",
    "Flickr30kT2IRetrieval",
    "FORBI2IRetrieval",
    "GLDv2I2IRetrieval",
    "GLDv2I2TRetrieval",
    "HatefulMemesI2TRetrieval",
    "HatefulMemesT2IRetrieval",
    "ImageCoDeT2IRetrieval",
    "InfoSeekIT2ITRetrieval",
    "InfoSeekIT2TRetrieval",
    "MemotionI2TRetrieval",
    "MemotionT2IRetrieval",
    "METI2IRetrieval",
    "MSCOCOI2TRetrieval",
    "MSCOCOT2IRetrieval",
    "NIGHTSI2IRetrieval",
    "OVENIT2ITRetrieval",
    "OVENIT2TRetrieval",
    "ROxfordEasyI2IRetrieval",
    "ROxfordMediumI2IRetrieval",
    "ROxfordHardI2IRetrieval",
    "RP2kI2IRetrieval",
    "RParisEasyI2IRetrieval",
    "RParisMediumI2IRetrieval",
    "RParisHardI2IRetrieval",
    "SciMMIRI2TRetrieval",
    "SciMMIRT2IRetrieval",
    "SketchyI2IRetrieval",
    "SOPI2IRetrieval",
    "StanfordCarsI2IRetrieval",
    "TUBerlinT2IRetrieval",
    "VidoreArxivQARetrieval",
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreTabfquadRetrieval",
    "VidoreTatdqaRetrieval",
    "VidoreShiftProjectRetrieval",
    "VidoreSyntheticDocQAAIRetrieval",
    "VidoreSyntheticDocQAEnergyRetrieval",
    "VidoreSyntheticDocQAGovernmentReportsRetrieval",
    "VidoreSyntheticDocQAHealthcareIndustryRetrieval",
    "VisualNewsI2TRetrieval",
    "VisualNewsT2IRetrieval",
    "VizWizIT2TRetrieval",
    "VQA2IT2TRetrieval",
    "WebQAT2ITRetrieval",
    "WebQAT2TRetrieval",
]

# Named so MIEB(Multilingual)'s CustomGrouping (below) can reuse it without
# depending on MIEB_LITE's own definition order.
_MIEB_LITE_TASKS = [
    # Image Classification
    "Country211",
    "DTD",
    "EuroSAT",
    "GTSRB",
    "OxfordPets",
    "PatchCamelyon",
    "RESISC45",
    "SUN397",
    # Clustering
    "ImageNetDog15Clustering",
    "TinyImageNetClustering",
    # ZeroShotClassification
    "CIFAR100ZeroShot",
    "Country211ZeroShot",
    "FER2013ZeroShot",
    "FGVCAircraftZeroShot",
    "Food101ZeroShot",
    "OxfordPetsZeroShot",
    "StanfordCarsZeroShot",
    # Any2AnyMultipleChoice
    "BLINKIT2IMultiChoice",
    "CVBenchCount",
    "CVBenchRelation",
    "CVBenchDepth",
    "CVBenchDistance",
    # ImageTextPairClassification
    "AROCocoOrder",
    "AROFlickrOrder",
    "AROVisualAttribution",
    "AROVisualRelation",
    "Winoground",
    "ImageCoDe",
    # VisualSTS
    "STS13VisualSTS",
    "STS15VisualSTS",
    "VisualSTS17Multilingual",
    "VisualSTS-b-Multilingual",
    # Any2AnyRetrieval
    "CIRRIT2IRetrieval",
    "CUB200I2IRetrieval",
    "Fashion200kI2TRetrieval",
    "HatefulMemesI2TRetrieval",
    "InfoSeekIT2TRetrieval",
    "NIGHTSI2IRetrieval",
    "OVENIT2TRetrieval",
    "RP2kI2IRetrieval",
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreTabfquadRetrieval",
    "VidoreTatdqaRetrieval",
    "VidoreShiftProjectRetrieval",
    "VidoreSyntheticDocQAAIRetrieval",
    "VisualNewsI2TRetrieval",
    "VQA2IT2TRetrieval",
    "WebQAT2ITRetrieval",
    "WITT2IRetrieval",
    "XM3600T2IRetrieval",
]

MIEB_ENG = MIEBBenchmark(
    name="MIEB(eng)",
    display_name="Image-Text, English",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-picture.svg",
    tasks=get_tasks(
        tasks=MIEB_common_tasks
        + [
            "VisualSTS17Eng",
            "VisualSTS-b-Eng",
        ],
    ),
    description="English image embedding quality across image classification (zero-shot and linear probing), clustering, retrieval, compositionality evaluation, document understanding, visual STS, and CV-centric tasks.",
    reference="https://arxiv.org/abs/2504.10471",
    contacts=["gowitheflow-1998", "isaac-chung"],
    citation=r"""
@inproceedings{xiao_mieb_2025,
  author = {Xiao, Chenghao and Chung, Isaac and Kerboua, Imene and Stirling, Jamie and Zhang, Xin and Kardos, M\'arton and Solomatin, Roman and Al Moubayed, Noura and Enevoldsen, Kenneth and Muennighoff, Niklas},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  month = {October},
  pages = {22187-22198},
  title = {MIEB: Massive Image Embedding Benchmark},
  year = {2025},
}
""",
)

MIEB_MULTILINGUAL = MIEBBenchmark(
    name="MIEB(Multilingual)",
    display_name="Image-Text, Multilingual",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-pictures.svg",
    tasks=get_tasks(
        tasks=MIEB_common_tasks
        + [
            "WITT2IRetrieval",
            "XFlickr30kCoT2IRetrieval",
            "XM3600T2IRetrieval",
            "VisualSTS17Eng",
            "VisualSTS-b-Eng",
            "VisualSTS17Multilingual",
            "VisualSTS-b-Multilingual",
        ],
    ),
    description="Multilingual image embedding quality across 39 languages, spanning image classification (zero-shot and linear probing), clustering, retrieval, compositionality evaluation, document understanding, visual STS, and CV-centric tasks. Extends MIEB(eng) with multilingual retrieval datasets and the multilingual portions of VisualSTS-b and VisualSTS-16.",
    reference="https://arxiv.org/abs/2504.10471",
    contacts=["gowitheflow-1998", "isaac-chung"],
    citation=r"""
@inproceedings{xiao_mieb_2025,
  author = {Xiao, Chenghao and Chung, Isaac and Kerboua, Imene and Stirling, Jamie and Zhang, Xin and Kardos, M\'arton and Solomatin, Roman and Al Moubayed, Noura and Enevoldsen, Kenneth and Muennighoff, Niklas},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  month = {October},
  pages = {22187-22198},
  title = {MIEB: Massive Image Embedding Benchmark},
  year = {2025},
}
""",
    aggregations=(
        BenchmarkAggregation.MEAN_TASK_TYPE,
        BenchmarkAggregation.TASK_TYPES,
        CustomGrouping(
            name="MIEB(eng) Task Mean",
            groups=(
                CustomGroup(
                    label="Task Mean",
                    tasks=get_tasks(
                        MIEB_common_tasks + ["VisualSTS17Eng", "VisualSTS-b-Eng"]
                    ),
                    description="Unweighted mean across MIEB(eng)'s task set (a strict subset of MIEB(Multilingual)'s) — not the same statistic as MIEB(eng)'s own Mean(TaskType).",
                ),
            ),
        ),
        CustomGrouping(
            name="MIEB(lite) Task Mean",
            groups=(
                CustomGroup(
                    label="Task Mean",
                    tasks=get_tasks(_MIEB_LITE_TASKS),
                    description="Unweighted mean across MIEB(lite)'s task set (a strict subset of MIEB(Multilingual)'s) — not the same statistic as MIEB(lite)'s own Mean(TaskType).",
                ),
            ),
        ),
    ),
)

MIEB_LITE = MIEBBenchmark(
    name="MIEB(lite)",
    display_name="Image-Text, Lite",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-map-landscape.svg",
    tasks=get_tasks(tasks=_MIEB_LITE_TASKS),
    description="Multilingual image embedding quality across the same task types as MIEB(Multilingual), designed to be run at a fraction of the cost while maintaining relative model rankings.",
    reference="https://arxiv.org/abs/2504.10471",
    contacts=["gowitheflow-1998", "isaac-chung"],
    citation=r"""
@inproceedings{xiao_mieb_2025,
  author = {Xiao, Chenghao and Chung, Isaac and Kerboua, Imene and Stirling, Jamie and Zhang, Xin and Kardos, M\'arton and Solomatin, Roman and Al Moubayed, Noura and Enevoldsen, Kenneth and Muennighoff, Niklas},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  month = {October},
  pages = {22187-22198},
  title = {MIEB: Massive Image Embedding Benchmark},
  year = {2025},
}
""",
)

MIEB_IMG = MIEBBenchmark(
    name="MIEB(Img)",
    display_name="Image only",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-pictures.svg",
    tasks=get_tasks(
        tasks=[
            "CUB200I2IRetrieval",
            "FORBI2IRetrieval",
            "GLDv2I2IRetrieval",
            "METI2IRetrieval",
            "NIGHTSI2IRetrieval",
            "ROxfordEasyI2IRetrieval",
            "ROxfordMediumI2IRetrieval",
            "ROxfordHardI2IRetrieval",
            "RP2kI2IRetrieval",
            "RParisEasyI2IRetrieval",
            "RParisMediumI2IRetrieval",
            "RParisHardI2IRetrieval",
            "SketchyI2IRetrieval",
            "SOPI2IRetrieval",
            "StanfordCarsI2IRetrieval",
            "Birdsnap",
            "Caltech101",
            "CIFAR10",
            "CIFAR100",
            "Country211",
            "DTD",
            "EuroSAT",
            "FER2013",
            "FGVCAircraft",
            "Food101Classification",
            "GTSRB",
            "Imagenet1k",
            "MNIST",
            "OxfordFlowersClassification",
            "OxfordPets",
            "PatchCamelyon",
            "RESISC45",
            "StanfordCars",
            "STL10",
            "SUN397",
            "UCF101",
            "CIFAR10Clustering",
            "CIFAR100Clustering",
            "ImageNetDog15Clustering",
            "ImageNet10Clustering",
            "TinyImageNetClustering",
            "VOC2007",
            "STS12VisualSTS",
            "STS13VisualSTS",
            "STS14VisualSTS",
            "STS15VisualSTS",
            "STS16VisualSTS",
            "STS17MultilingualVisualSTS",
            "STSBenchmarkMultilingualVisualSTS",
        ],
    ),
    description="Image-only embedding quality across retrieval, classification, clustering, and visual STS, excluding tasks that require a text encoder.",
    reference="https://arxiv.org/abs/2504.10471",
    citation=r"""
@inproceedings{xiao_mieb_2025,
  author = {Xiao, Chenghao and Chung, Isaac and Kerboua, Imene and Stirling, Jamie and Zhang, Xin and Kardos, M\'arton and Solomatin, Roman and Al Moubayed, Noura and Enevoldsen, Kenneth and Muennighoff, Niklas},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  month = {October},
  pages = {22187-22198},
  title = {MIEB: Massive Image Embedding Benchmark},
  year = {2025},
}
""",
    contacts=["gowitheflow-1998", "isaac-chung"],
)

BEIR_PL = Benchmark(
    name="BEIR-PL",
    tasks=get_tasks(
        languages=["pol"],
        tasks=[
            "MSMARCO-PL",
            "TRECCOVID-PL",
            "NFCorpus-PL",
            "NQ-PL",
            "HotpotQA-PL",
            "FiQA-PL",
            "ArguAna-PL",
            "Touche2020-PL",
            "CQADupstackRetrieval-PL",
            "Quora-PL",
            "DBPedia-PL",
            "SCIDOCS-PL",
            "SciFact-PL",
        ],
        eval_splits=["test"],
    ),
    description="Zero-shot retrieval quality in Polish across the BEIR task suite, covering biomedical, financial, legal, and general knowledge domains.",
    reference="https://arxiv.org/abs/2305.19840",
    citation=r"""
@inproceedings{wojtasik_beir-pl_2024,
  address = {Torino, Italia},
  archiveprefix = {arXiv},
  author = {Wojtasik, Konrad and Wo{\l}owiec, Kacper and Shishkin, Vadim and Janz, Arkadiusz and Piasecki, Maciej},
  booktitle = {Proceedings of the 2024 Joint International Conference on Computational Linguistics, Language Resources and Evaluation ({LREC}-{COLING} 2024)},
  editor = {Calzolari, Nicoletta and Kan, Min-Yen and Hoste, Veronique and Lenci, Alessandro and Sakti, Sakriani and Xue, Nianwen},
  eprint = {2305.19840},
  month = {may},
  pages = {2149--2160},
  publisher = {ELRA and ICCL},
  title = {{BEIR}-{PL}: Zero Shot Information Retrieval Benchmark for the {P}olish Language},
  url = {https://aclanthology.org/2024.lrec-main.194/},
  year = {2024},
}
""",
)

BUILT_MTEB = Benchmark(
    name="BuiltBench(eng)",
    tasks=get_tasks(
        tasks=[
            "BuiltBenchClusteringP2P",
            "BuiltBenchClusteringS2S",
            "BuiltBenchRetrieval",
            "BuiltBenchReranking",
        ],
    ),
    description="Text embedding quality in the built environment domain across clustering, retrieval, and reranking, spanning architecture, engineering, construction, and operations management.",
    reference="https://doi.org/10.1038/s41598-025-09052-5",
    citation=r"""
@article{shahinmoghadam_benchmarking_2025,
  author = {Shahinmoghadam, Mehrzad and Motamedi, Ali},
  doi = {10.1038/s41598-025-09052-5},
  issn = {2045-2322},
  journal = {Scientific Reports},
  month = {July},
  number = {1},
  publisher = {Springer Science and Business Media LLC},
  title = {Benchmarking pre-trained text embedding models in aligning built asset information},
  url = {https://doi.org/10.1038/s41598-025-09052-5},
  volume = {15},
  year = {2025},
}
""",
    contacts=["mehrzadshm"],
)

ENCODECHKA = Benchmark(
    name="Encodechka",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                # PI
                "RUParaPhraserSTS",
                # SA
                "SentiRuEval2016",
                # TI
                "RuToxicOKMLCUPClassification",
                # IA
                "InappropriatenessClassificationv2",
                # IC, ICX
                "RuNLUIntentClassification",
            ]
        )
        +
        # NLI
        get_tasks(tasks=["XNLI"], eval_splits=["test"], languages=["rus-Cyrl"])
        # STS
        + get_tasks(
            tasks=["RuSTSBenchmarkSTS"],
            eval_splits=["validation"],
            languages=["rus-Cyrl"],
        ),
    ),
    description="Russian text embedding quality across paraphrase identification, sentiment analysis, toxicity classification, intent classification, natural language inference, and semantic similarity.",
    reference="https://github.com/avidale/encodechka",
    citation=None,
)

VIDORE = Benchmark(
    name="ViDoRe(v1)",
    display_name="ViDoRe",
    version="v1",
    tasks=get_tasks(
        tasks=[
            "VidoreArxivQARetrieval",
            "VidoreDocVQARetrieval",
            "VidoreInfoVQARetrieval",
            "VidoreTabfquadRetrieval",
            "VidoreTatdqaRetrieval",
            "VidoreShiftProjectRetrieval",
            "VidoreSyntheticDocQAAIRetrieval",
            "VidoreSyntheticDocQAEnergyRetrieval",
            "VidoreSyntheticDocQAGovernmentReportsRetrieval",
            "VidoreSyntheticDocQAHealthcareIndustryRetrieval",
        ],
    ),
    description="Visual document retrieval across diverse document types and domains, matching natural language queries to document page images.",
    reference="https://openreview.net/forum?id=ogjBpZ8uSi",
    citation=r"""
@inproceedings{faysse_colpali_2025,
  archiveprefix = {arXiv},
  author = {Manuel Faysse and Hugues Sibille and Tony Wu and Bilel Omrani and Gautier Viaud and CELINE HUDELOT and Pierre Colombo},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  eprint = {2407.01449},
  title = {ColPali: Efficient Document Retrieval with Vision Language Models},
  url = {https://openreview.net/forum?id=ogjBpZ8uSi},
  year = {2025},
}
""",
)

VIDORE_V2 = Benchmark(
    name="ViDoRe(v2)",
    display_name="ViDoRe",
    version="v2",
    tasks=get_tasks(
        tasks=[
            "Vidore2ESGReportsRetrieval",
            "Vidore2EconomicsReportsRetrieval",
            "Vidore2BioMedicalLecturesRetrieval",
            "Vidore2ESGReportsHLRetrieval",
        ],
    ),
    description="Visual document retrieval across ESG reports, economics reports, biomedical lectures, and related enterprise document types, matching natural language queries to document page images.",
    reference="https://openreview.net/forum?id=ogjBpZ8uSi",
    citation=r"""
@article{mace_vidore_2025,
  author = {Macé, Quentin and Loison António and Faysse, Manuel},
  journal = {arXiv preprint arXiv:2505.17166},
  title = {ViDoRe Benchmark V2: Raising the Bar for Visual Retrieval},
  year = {2025},
}
""",
)

VIDORE_V3 = VidoreBenchmark(
    name="ViDoRe(v3)",
    version="v3",
    display_name="ViDoRe",
    language_view=[
        "deu-Latn",
        "eng-Latn",
        "fra-Latn",
        "ita-Latn",
        "por-Latn",
        "spa-Latn",
    ],
    icon="https://cdn-uploads.huggingface.co/production/uploads/66e16a677c2eb2da5109fb5c/x99xqw__fl2UaPbiIdC_f.png",
    tasks=get_tasks(
        tasks=[
            "Vidore3FinanceEnRetrieval",
            "Vidore3IndustrialRetrieval",
            "Vidore3ComputerScienceRetrieval",
            "Vidore3PharmaceuticalsRetrieval",
            "Vidore3HrRetrieval",
            "Vidore3FinanceFrRetrieval",
            "Vidore3PhysicsRetrieval",
            "Vidore3EnergyRetrieval",
            "Vidore3TelecomRetrieval",
            "Vidore3NuclearRetrieval",
        ]
    ),
    description="Visual document retrieval across multi-modal enterprise documents spanning finance, industrial, computer science, pharmaceutical, and other professional domains. Includes both open and closed datasets; to submit results on private tasks, please [open an issue](https://github.com/embeddings-benchmark/mteb/issues?template=eval_request.yaml).",
    reference="https://aclanthology.org/2026.acl-long.755/",
    citation=r"""
@inproceedings{loison_vidore_2026,
  address = {San Diego, California, United States},
  author = {Loison, Ant{\'o}nio and Mac{\'e}, Quentin and Edy, Antoine and Xing, Victor and Balough, Tom and Moreira, Gabriel de Souza P. and Liu, Bo and Faysse, Manuel and Hudelot, Celine and Viaud, Gautier},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2026.acl-long.755},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-390-6},
  month = {jul},
  pages = {16570--16600},
  publisher = {Association for Computational Linguistics},
  title = {{V}i{D}o{R}e {V}3: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios},
  url = {https://aclanthology.org/2026.acl-long.755/},
  year = {2026},
}
""",
)

VIDORE_V3_1 = VidoreBenchmark(
    name="ViDoRe(v3.1)",
    version="v3 Image+Text",
    display_name="ViDoRe",
    language_view=[
        "deu-Latn",
        "eng-Latn",
        "fra-Latn",
        "ita-Latn",
        "por-Latn",
        "spa-Latn",
    ],
    icon="https://cdn-uploads.huggingface.co/production/uploads/66e16a677c2eb2da5109fb5c/x99xqw__fl2UaPbiIdC_f.png",
    tasks=get_tasks(
        tasks=[
            "Vidore3FinanceEnRetrieval.v2",
            "Vidore3IndustrialRetrieval.v2",
            "Vidore3ComputerScienceRetrieval.v2",
            "Vidore3PharmaceuticalsRetrieval.v2",
            "Vidore3HrRetrieval.v2",
            "Vidore3FinanceFrRetrieval.v2",
            "Vidore3PhysicsRetrieval.v2",
            "Vidore3EnergyRetrieval.v2",
            "Vidore3TelecomRetrieval.v2",
            "Vidore3NuclearRetrieval.v2",
        ]
    ),
    description="Visual document retrieval across multi-modal enterprise documents spanning finance, industrial, computer science, pharmaceutical, and other professional domains. Includes both open and closed datasets; to submit results on private tasks, please [open an issue](https://github.com/embeddings-benchmark/mteb/issues?template=eval_request.yaml). v3.1 adds markdown derived from OCR to support text-only and joint image-text baselines.",
    reference="https://aclanthology.org/2026.acl-long.755/",
    citation=r"""
@inproceedings{loison_vidore_2026,
  address = {San Diego, California, United States},
  author = {Loison, Ant{\'o}nio and Mac{\'e}, Quentin and Edy, Antoine and Xing, Victor and Balough, Tom and Moreira, Gabriel de Souza P. and Liu, Bo and Faysse, Manuel and Hudelot, Celine and Viaud, Gautier},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2026.acl-long.755},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-390-6},
  month = {jul},
  pages = {16570--16600},
  publisher = {Association for Computational Linguistics},
  title = {{V}i{D}o{R}e {V}3: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios},
  url = {https://aclanthology.org/2026.acl-long.755/},
  year = {2026},
}
""",
)

_VIDORE_V3_1_RERANKING_BM25S = [
    "Vidore3ComputerScienceBM25sReranking.v2",
    "Vidore3EnergyBM25sReranking.v2",
    "Vidore3FinanceEnBM25sReranking.v2",
    "Vidore3FinanceFrBM25sReranking.v2",
    "Vidore3HrBM25sReranking.v2",
    "Vidore3IndustrialBM25sReranking.v2",
    "Vidore3PharmaceuticalsBM25sReranking.v2",
    "Vidore3PhysicsBM25sReranking.v2",
    "Vidore3TelecomBM25sReranking.v2",
    "Vidore3NuclearBM25sReranking.v2",
]
_VIDORE_V3_1_RERANKING_BGEM3 = [
    "Vidore3ComputerScienceBGEm3Reranking.v2",
    "Vidore3EnergyBGEm3Reranking.v2",
    "Vidore3FinanceEnBGEm3Reranking.v2",
    "Vidore3FinanceFrBGEm3Reranking.v2",
    "Vidore3HrBGEm3Reranking.v2",
    "Vidore3IndustrialBGEm3Reranking.v2",
    "Vidore3PharmaceuticalsBGEm3Reranking.v2",
    "Vidore3PhysicsBGEm3Reranking.v2",
    "Vidore3TelecomBGEm3Reranking.v2",
    "Vidore3NuclearBGEm3Reranking.v2",
]
_VIDORE_V3_1_RERANKING_QWEN3_VL_EMBEDDING_2B = [
    "Vidore3ComputerScienceQwen3VLEmbedding2BReranking.v2",
    "Vidore3EnergyQwen3VLEmbedding2BReranking.v2",
    "Vidore3FinanceEnQwen3VLEmbedding2BReranking.v2",
    "Vidore3FinanceFrQwen3VLEmbedding2BReranking.v2",
    "Vidore3HrQwen3VLEmbedding2BReranking.v2",
    "Vidore3IndustrialQwen3VLEmbedding2BReranking.v2",
    "Vidore3PharmaceuticalsQwen3VLEmbedding2BReranking.v2",
    "Vidore3PhysicsQwen3VLEmbedding2BReranking.v2",
    "Vidore3TelecomQwen3VLEmbedding2BReranking.v2",
    "Vidore3NuclearQwen3VLEmbedding2BReranking.v2",
]
_VIDORE_V3_1_RERANKING_NEMOTRON_3_5_EMBED_8B = [
    "Vidore3ComputerScienceNemotron35Embed8BReranking.v2",
    "Vidore3EnergyNemotron35Embed8BReranking.v2",
    "Vidore3FinanceEnNemotron35Embed8BReranking.v2",
    "Vidore3FinanceFrNemotron35Embed8BReranking.v2",
    "Vidore3HrNemotron35Embed8BReranking.v2",
    "Vidore3IndustrialNemotron35Embed8BReranking.v2",
    "Vidore3PharmaceuticalsNemotron35Embed8BReranking.v2",
    "Vidore3PhysicsNemotron35Embed8BReranking.v2",
    "Vidore3TelecomNemotron35Embed8BReranking.v2",
    "Vidore3NuclearNemotron35Embed8BReranking.v2",
]

VIDORE_V3_1_RERANKING = VidoreBenchmark(
    name="ViDoRe(v3.1, reranking)",
    version="v3.1 Reranking",
    aliases=["ViDoRe(v3.1, reranking, beta)"],
    display_name="ViDoRe",
    language_view=[
        "deu-Latn",
        "eng-Latn",
        "fra-Latn",
        "ita-Latn",
        "por-Latn",
        "spa-Latn",
    ],
    icon="https://cdn-uploads.huggingface.co/production/uploads/66e16a677c2eb2da5109fb5c/x99xqw__fl2UaPbiIdC_f.png",
    tasks=get_tasks(
        tasks=_VIDORE_V3_1_RERANKING_BM25S
        + _VIDORE_V3_1_RERANKING_BGEM3
        + _VIDORE_V3_1_RERANKING_QWEN3_VL_EMBEDDING_2B
        + _VIDORE_V3_1_RERANKING_NEMOTRON_3_5_EMBED_8B
    ),
    description="Reranking of visual documents on the ViDoRe v3.1 domains. For each domain, the candidates are the top-50 pages retrieved by one of four first-stage retrievers; BM25, bge-m3, Qwen3-VL-Embedding-2B and Nemotron-3.5-Embed-8B, so rerankers are compared on candidate lists from various model types. Includes both open and closed datasets; to submit results on private tasks, please [open an issue](https://github.com/embeddings-benchmark/mteb/issues?template=eval_request.yaml).",
    reference="https://aclanthology.org/2026.acl-long.755/",
    citation=r"""
@inproceedings{loison_vidore_2026,
  address = {San Diego, California, United States},
  author = {Loison, Ant{\'o}nio and Mac{\'e}, Quentin and Edy, Antoine and Xing, Victor and Balough, Tom and Moreira, Gabriel de Souza P. and Liu, Bo and Faysse, Manuel and Hudelot, Celine and Viaud, Gautier},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2026.acl-long.755},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-390-6},
  month = {jul},
  pages = {16570--16600},
  publisher = {Association for Computational Linguistics},
  title = {{V}i{D}o{R}e {V}3: A Comprehensive Evaluation of Retrieval Augmented Generation in Complex Real-World Scenarios},
  url = {https://aclanthology.org/2026.acl-long.755/},
  year = {2026},
}
""",
    aggregations=(
        BenchmarkAggregation.MEAN_TASK,
        BenchmarkAggregation.PUBLIC_PRIVATE,
        CustomGrouping(
            name="First-stage retriever",
            groups=(
                CustomGroup(
                    label="BM25s",
                    tasks=get_tasks(tasks=_VIDORE_V3_1_RERANKING_BM25S),
                    description="Mean over the domains when reranking the top-50 candidates retrieved by mteb/baseline-bm25s.",
                ),
                CustomGroup(
                    label="BGE-M3",
                    tasks=get_tasks(tasks=_VIDORE_V3_1_RERANKING_BGEM3),
                    description="Mean over the domains when reranking the top-50 candidates retrieved by BAAI/bge-m3.",
                ),
                CustomGroup(
                    label="Qwen3-VL-Embedding-2B",
                    tasks=get_tasks(tasks=_VIDORE_V3_1_RERANKING_QWEN3_VL_EMBEDDING_2B),
                    description="Mean over the domains when reranking the top-50 candidates retrieved by Qwen/Qwen3-VL-Embedding-2B.",
                ),
                CustomGroup(
                    label="Nemotron-3.5-Embed-8B",
                    tasks=get_tasks(tasks=_VIDORE_V3_1_RERANKING_NEMOTRON_3_5_EMBED_8B),
                    description="Mean over the domains when reranking the top-50 candidates retrieved by nvidia/Nemotron-3.5-Embed-8B-BF16.",
                ),
            ),
        ),
    ),
)


VISUAL_DOCUMENT_RETRIEVAL = Benchmark(
    name="ViDoRe(v1&v2)",
    version="v1&v2",
    aliases=["VisualDocumentRetrieval"],
    display_name="ViDoRe",
    tasks=get_tasks(
        tasks=[
            # v1
            "VidoreArxivQARetrieval",
            "VidoreDocVQARetrieval",
            "VidoreInfoVQARetrieval",
            "VidoreTabfquadRetrieval",
            "VidoreTatdqaRetrieval",
            "VidoreShiftProjectRetrieval",
            "VidoreSyntheticDocQAAIRetrieval",
            "VidoreSyntheticDocQAEnergyRetrieval",
            "VidoreSyntheticDocQAGovernmentReportsRetrieval",
            "VidoreSyntheticDocQAHealthcareIndustryRetrieval",
            # v2
            "Vidore2ESGReportsRetrieval",
            "Vidore2EconomicsReportsRetrieval",
            "Vidore2BioMedicalLecturesRetrieval",
            "Vidore2ESGReportsHLRetrieval",
        ],
    ),
    description="Visual document retrieval across diverse document types and domains, combining the ViDoRe v1 and v2 task sets.",
    reference="https://openreview.net/forum?id=ogjBpZ8uSi",
    citation=r"""
@article{mace_vidore_2025,
  author = {Macé, Quentin and Loison António and Faysse, Manuel},
  journal = {arXiv preprint arXiv:2505.17166},
  title = {ViDoRe Benchmark V2: Raising the Bar for Visual Retrieval},
  year = {2025},
}
""",
    aggregations=(BenchmarkAggregation.MEAN_TASK,),
    show_zero_shot=False,
)

R2MED = Benchmark(
    name="R2MED",
    display_name="Reasoning-driven medical retrieval",
    tasks=get_tasks(
        tasks=[
            "R2MEDBiologyRetrieval",
            "R2MEDBioinformaticsRetrieval",
            "R2MEDMedicalSciencesRetrieval",
            "R2MEDMedXpertQAExamRetrieval",
            "R2MEDMedQADiagRetrieval",
            "R2MEDPMCTreatmentRetrieval",
            "R2MEDPMCClinicalRetrieval",
            "R2MEDIIYiClinicalRetrieval",
        ]
    ),
    description="Reasoning-driven medical retrieval quality across biology, bioinformatics, medical sciences, clinical, and treatment scenarios, requiring models to perform multi-step reasoning over medical literature.",
    reference="https://r2med.github.io/",
    citation=r"""
@inproceedings{zhang_r2med_2026,
  author = {Zhang, Xiangxu and Li, Lei and Liu, Zheng and Zhou, Xiao},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/2026.emnlp-main.2138},
  pages = {48600–48637},
  publisher = {Association for Computational Linguistics},
  title = {R2MED: A Benchmark for Reasoning-Driven Medical Retrieval},
  url = {https://doi.org/10.18653/2026.emnlp-main.2138},
  year = {2026},
}
""",
)

VN_MTEB = Benchmark(
    name="VN-MTEB (vie, v1)",
    version="v1",
    display_name="Vietnamese",
    icon="https://raw.githubusercontent.com/lipis/flag-icons/refs/heads/main/flags/4x3/vn.svg",
    tasks=get_tasks(
        languages=["vie"],
        exclusive_language_filter=True,
        tasks=[
            # Retrieval
            "ArguAna-VN",
            "SciFact-VN",
            "ClimateFEVER-VN",
            "FEVER-VN",
            "DBPedia-VN",
            "NQ-VN",
            "HotpotQA-VN",
            "MSMARCO-VN",
            "TRECCOVID-VN",
            "FiQA2018-VN",
            "NFCorpus-VN",
            "SCIDOCS-VN",
            "Touche2020-VN",
            "Quora-VN",
            "CQADupstackAndroid-VN",
            "CQADupstackGis-VN",
            "CQADupstackMathematica-VN",
            "CQADupstackPhysics-VN",
            "CQADupstackProgrammers-VN",
            "CQADupstackStats-VN",
            "CQADupstackTex-VN",
            "CQADupstackUnix-VN",
            "CQADupstackWebmasters-VN",
            "CQADupstackWordpress-VN",
            # Classification
            "Banking77VNClassification",
            "EmotionVNClassification",
            "AmazonCounterfactualVNClassification",
            "MTOPDomainVNClassification",
            "TweetSentimentExtractionVNClassification",
            "ToxicConversationsVNClassification",
            "ImdbVNClassification",
            "MTOPIntentVNClassification",
            "MassiveScenarioVNClassification",
            "MassiveIntentVNClassification",
            "AmazonReviewsVNClassification",
            "AmazonPolarityVNClassification",
            # Pair Classification
            "SprintDuplicateQuestions-VN",
            "TwitterSemEval2015-VN",
            "TwitterURLCorpus-VN",
            # Clustering
            "TwentyNewsgroupsClustering-VN",
            "RedditClusteringP2P-VN",
            "StackExchangeClusteringP2P-VN",
            "StackExchangeClustering-VN",
            "RedditClustering-VN",
            # Reranking
            "SciDocsRR-VN",
            "AskUbuntuDupQuestions-VN",
            "StackOverflowDupQuestions-VN",
            # STS
            "BIOSSES-VN",
            "SICK-R-VN",
            "STSBenchmark-VN",
        ],
    ),
    description="Vietnamese text embedding quality across retrieval, classification, pair classification, clustering, reranking, and semantic similarity.",
    reference="https://aclanthology.org/2026.findings-eacl.86/",
    citation=r"""
@inproceedings{pham_vn-mteb_2026,
  address = {Rabat, Morocco},
  author = {Pham, Loc and Luu, Tung and Vo, Thu and Nguyen, Minh and Hoang, Viet},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {EACL} 2026},
  doi = {10.18653/v1/2026.findings-eacl.86},
  editor = {Demberg, Vera and Inui, Kentaro and Marquez, Llu{\'i}s},
  isbn = {979-8-89176-386-9},
  month = {mar},
  pages = {1705--1725},
  publisher = {Association for Computational Linguistics},
  title = {{VN}-{MTEB}: {V}ietnamese Massive Text Embedding Benchmark},
  url = {https://aclanthology.org/2026.findings-eacl.86/},
  year = {2026},
}
""",
    contacts=["BaoLocPham"],
)

MTEB_THA = Benchmark(
    name="MTEB(tha, v1)",
    version="v1",
    aliases=["MTEB(tha)"],
    display_name="Thai",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/th.svg",
    tasks=get_tasks(
        languages=["tha"],
        tasks=[
            # Classification (4) — native Thai or purpose-built; no machine-translated tasks
            "MTOPDomainClassification",
            "MTOPIntentClassification",
            "SIB200Classification",
            "WisesightSentimentClassification.v2",
            # Clustering (1)
            "SIB200ClusteringS2S",
            # PairClassification (1)
            "XNLI",
            # Reranking (2)
            "MIRACLReranking",
            "MultiLongDocReranking",
            # Retrieval (7) — human-judged or human-translated
            "BelebeleRetrieval",
            "MIRACLRetrievalHardNegatives.v2",
            "MKQARetrieval",
            "MrTidyRetrieval",
            "MultiLongDocRetrieval",
            "WebFAQRetrieval",
            "XQuADRetrieval",
        ],
    ),
    description="Thai text embedding quality across classification, clustering, pair classification, reranking, and retrieval. Tasks are native Thai or high-quality human translations; machine-translated and cross-lingual tasks are excluded.",
    reference=None,
    citation=None,
    contacts=["anusoft"],
)

MTEB_ARA = Benchmark(
    name="MTEB(ara, v1)",
    aliases=["MTEB(ara)"],
    display_name="Arabic",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/arab.svg",
    tasks=MTEBTasks(
        (
            # Subsets are listed explicitly: several of these tasks are multilingual, and a plain
            # `languages=["ara"]` filter would also pull in pairs such as MLQA ara-deu or the
            # Belebele dialect and romanized variants. Cross-lingual subsets are Arabic <-> English only.
            # Retrieval (Arabic queries and documents, plus Arabic <-> English cross-lingual subsets)
            get_task(
                "MIRACLRetrievalHardNegatives.v2",
                hf_subsets=["ar"],
                eval_splits=["dev"],
            ),
            get_task("XQuADRetrieval", hf_subsets=["ar"], eval_splits=["validation"]),
            get_task(
                "MLQARetrieval",
                hf_subsets=["ara-ara", "ara-eng", "eng-ara"],
                eval_splits=["test"],
            ),
            get_task(
                "BelebeleRetrieval",
                hf_subsets=[
                    "arb_Arab-arb_Arab",
                    "arb_Arab-eng_Latn",
                    "eng_Latn-arb_Arab",
                ],
                eval_splits=["test"],
            ),
            get_task(
                "XPQARetrieval",
                hf_subsets=["ara-ara", "eng-ara"],
                eval_splits=["test"],
            ),
            # Reranking
            get_task("NamaaMrTydiReranking"),
            # STS
            get_task("STS17", hf_subsets=["ar-ar", "en-ar"], eval_splits=["test"]),
            get_task("SemRel24STS", hf_subsets=["arb"], eval_splits=["test"]),
            # Pair classification
            get_task("XNLI", hf_subsets=["ar"], eval_splits=["test"]),
            get_task("ArEntail"),
            # Classification
            get_task("AJGT.v2"),
            get_task("TweetEmotionClassification.v2"),
            get_task("TweetSarcasmClassification.v2"),
            get_task("HotelReviewSentimentClassification.v2"),
            # Clustering
            get_task("SIB200ClusteringS2S.v2", hf_subsets=["arb_Arab"]),
            # Bitext mining (Arabic <-> English only)
            get_task(
                "FloresBitextMining",
                hf_subsets=["arb_Arab-eng_Latn", "eng_Latn-arb_Arab"],
                eval_splits=["devtest"],
            ),
            get_task("Tatoeba", hf_subsets=["ara-eng"], eval_splits=["test"]),
        )
    ),
    description="Arabic text embedding quality across retrieval, reranking, STS, pair classification, classification, clustering and Arabic-English bitext mining. Tasks use human-written or human-translated data; machine-translated and LM-generated tasks are excluded.",
    reference=None,
    citation=None,
    contacts=["mahmoudzahran01"],
)

JINA_VDR = Benchmark(
    name="JinaVDR",
    display_name="Jina Visual Document Retrieval",
    tasks=get_tasks(
        tasks=[
            "JinaVDRMedicalPrescriptionsRetrieval",
            "JinaVDRStanfordSlideRetrieval",
            "JinaVDRDonutVQAISynHMPRetrieval",
            "JinaVDRTableVQARetrieval",
            "JinaVDRChartQARetrieval",
            "JinaVDRTQARetrieval",
            "JinaVDROpenAINewsRetrieval",
            "JinaVDREuropeanaDeNewsRetrieval",
            "JinaVDREuropeanaEsNewsRetrieval",
            "JinaVDREuropeanaItScansRetrieval",
            "JinaVDREuropeanaNlLegalRetrieval",
            "JinaVDRHindiGovVQARetrieval",
            "JinaVDRAutomobileCatelogRetrieval",
            "JinaVDRBeveragesCatalogueRetrieval",
            "JinaVDRRamensBenchmarkRetrieval",
            "JinaVDRJDocQARetrieval",
            "JinaVDRHungarianDocQARetrieval",
            "JinaVDRArabicChartQARetrieval",
            "JinaVDRArabicInfographicsVQARetrieval",
            "JinaVDROWIDChartsRetrieval",
            "JinaVDRMPMQARetrieval",
            "JinaVDRJina2024YearlyBookRetrieval",
            "JinaVDRWikimediaCommonsMapsRetrieval",
            "JinaVDRPlotQARetrieval",
            "JinaVDRMMTabRetrieval",
            "JinaVDRCharXivOCRRetrieval",
            "JinaVDRStudentEnrollmentSyntheticRetrieval",
            "JinaVDRGitHubReadmeRetrieval",
            "JinaVDRTweetStockSyntheticsRetrieval",
            "JinaVDRAirbnbSyntheticRetrieval",
            "JinaVDRShanghaiMasterPlanRetrieval",
            "JinaVDRWikimediaCommonsDocumentsRetrieval",
            "JinaVDREuropeanaFrNewsRetrieval",
            "JinaVDRDocQAHealthcareIndustryRetrieval",
            "JinaVDRDocQAAI",
            "JinaVDRShiftProjectRetrieval",
            "JinaVDRTatQARetrieval",
            "JinaVDRInfovqaRetrieval",
            "JinaVDRDocVQARetrieval",
            "JinaVDRDocQAGovReportRetrieval",
            "JinaVDRTabFQuadRetrieval",
            "JinaVDRDocQAEnergyRetrieval",
            "JinaVDRArxivQARetrieval",
        ],
    ),
    description="Visual document retrieval across multilingual, domain-diverse, and layout-rich document types, spanning medical, legal, financial, technical, and other domains across multiple languages.",
    reference="https://aclanthology.org/2025.mrl-main.36/",
    citation=r"""@inproceedings{gunther_jina-embeddings-v4_2025,
  address = {Suzhuo, China},
  author = {G{\"u}nther, Michael and Sturua, Saba and Akram, Mohammad Kalim and Mohr, Isabelle and Ungureanu, Andrei and Wang, Bo and Eslami, Sedigheh and Martens, Scott and Werk, Maximilian and Wang, Nan and Xiao, Han},
  booktitle = {Proceedings of the 5th Workshop on Multilingual Representation Learning ({MRL} 2025)},
  doi = {10.18653/v1/2025.mrl-main.36},
  editor = {Adelani, David Ifeoluwa and Arnett, Catherine and Ataman, Duygu and Chang, Tyler A. and Gonen, Hila and Raja, Rahul and Schmidt, Fabian and Stap, David and Wang, Jiayi},
  isbn = {979-8-89176-345-6},
  month = {nov},
  pages = {531--550},
  publisher = {Association for Computational Linguistics},
  title = {jina-embeddings-v4: Universal Embeddings for Multimodal Multilingual Retrieval},
  url = {https://aclanthology.org/2025.mrl-main.36/},
  year = {2025},
}""",
)

HUME = HUMEBenchmark(
    name="HUME(v1)",
    version="v1",
    display_name="Human Benchmark",
    # icon="https://raw.githubusercontent.com/huggingface/benchmarks/main/benchmarks/assets/hume.png",
    tasks=get_tasks(
        tasks=[
            "HUMEEmotionClassification",
            "HUMEToxicConversationsClassification",
            "HUMETweetSentimentExtractionClassification",
            "HUMEMultilingualSentimentClassification",
            "HUMEArxivClusteringP2P",
            "HUMERedditClusteringP2P",
            "HUMEWikiCitiesClustering",
            "HUMESIB200ClusteringS2S",
            "HUMECore17InstructionReranking",
            "HUMENews21InstructionReranking",
            "HUMERobust04InstructionReranking",
            "HUMEWikipediaRerankingMultilingual",
            "HUMESICK-R",
            "HUMESTS12",
            "HUMESTSBenchmark",
            "HUMESTS22",
        ],
        languages=[
            "eng-Latn",
            "ara-Arab",
            "rus-Cyrl",
            "dan-Latn",
            "nob-Latn",
        ],
    ),
    description="Text embedding performance benchmarked against human annotator scores across classification, clustering, reranking, and semantic similarity tasks, capturing where models exceed or fall short of human-level judgment.",
    reference=None,
    citation=None,
    contacts=["AdnanElAssadi56", "KennethEnevoldsen", "isaac-chung", "Samoed"],
)

JMTEB_V2 = Benchmark(
    name="JMTEB(v2)",
    version="v2",
    display_name="Japanese",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/jp.svg",
    tasks=get_tasks(
        languages=["jpn"],
        tasks=[
            # Clustering (3)
            "LivedoorNewsClustering.v2",
            "MewsC16JaClustering",
            "SIB200ClusteringS2S",
            # Classification (7)
            "AmazonReviewsClassification",
            "AmazonCounterfactualClassification",
            "MassiveIntentClassification",
            "MassiveScenarioClassification",
            "JapaneseSentimentClassification",
            "SIB200Classification",
            "WRIMEClassification",
            # STS (2)
            "JSTS",
            "JSICK",
            # Retrieval (11)
            "JaqketRetrieval",
            "MrTidyRetrieval",
            "JaGovFaqsRetrieval",
            "NLPJournalTitleAbsRetrieval.V2",
            "NLPJournalTitleIntroRetrieval.V2",
            "NLPJournalAbsIntroRetrieval.V2",
            "NLPJournalAbsArticleRetrieval.V2",
            "JaCWIRRetrieval",
            "MIRACLRetrieval",
            "MintakaRetrieval",
            "MultiLongDocRetrieval",
            # Reranking (5)
            "ESCIReranking",
            "JQaRAReranking",
            "JaCWIRReranking",
            "MIRACLReranking",
            "MultiLongDocReranking",
        ],
    ),
    description="Japanese text embedding quality across clustering, classification, semantic similarity, retrieval, and reranking. v2 extends the benchmark to 28 datasets for more comprehensive evaluation compared with MTEB(jpn, v1).",
    reference="https://github.com/sbintuitions/JMTEB",
    citation=r"""
@inproceedings{li_jmteb_2026,
  address = {Palma de Mallorca, Spain},
  author = {Li, Shengzhe and Ohagi, Masaya and Ri, Ryokan and Fukuchi, Akihiko and Shibata, Tomohide and Kawahara, Daisuke},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference},
  doi = {10.63317/5ouzpv2f2f6k},
  month = may,
  pages = {7423--7434},
  publisher = {ELRA Language Resource Association},
  title = {{JMTEB} and {JMTEB}-lite: {J}apanese Massive Text Embedding Benchmark and Its Lightweight Version},
  url = {https://aclanthology.org/2026.lrec-1.588/},
  year = {2026},
}
""",
    contacts=["lsz05"],
)

JMTEB_LITE_V1 = Benchmark(
    name="JMTEB-lite(v1)",
    version="v1",
    display_name="Japanese Lite",
    icon="https://github.com/lipis/flag-icons/raw/260c91531be024944c6514130c5defb2ebb02b7d/flags/4x3/jp.svg",
    tasks=get_tasks(
        languages=["jpn"],
        tasks=[
            # Clustering (3)
            "LivedoorNewsClustering.v2",
            "MewsC16JaClustering",
            "SIB200ClusteringS2S",
            # Classification (7)
            "AmazonReviewsClassification",
            "AmazonCounterfactualClassification",
            "MassiveIntentClassification",
            "MassiveScenarioClassification",
            "JapaneseSentimentClassification",
            "SIB200Classification",
            "WRIMEClassification",
            # STS (2)
            "JSTS",
            "JSICK",
            # Retrieval (11)
            "JaqketRetrievalLite",
            "MrTyDiJaRetrievalLite",
            "JaGovFaqsRetrieval",
            "NLPJournalTitleAbsRetrieval.V2",
            "NLPJournalTitleIntroRetrieval.V2",
            "NLPJournalAbsIntroRetrieval.V2",
            "NLPJournalAbsArticleRetrieval.V2",
            "JaCWIRRetrievalLite",
            "MIRACLJaRetrievalLite",
            "MintakaRetrieval",
            "MultiLongDocRetrieval",
            # Reranking (5)
            "ESCIReranking",
            "JQaRARerankingLite",
            "JaCWIRRerankingLite",
            "MIRACLReranking",
            "MultiLongDocReranking",
        ],
    ),
    description="Japanese text embedding quality across clustering, classification, semantic similarity, retrieval, and reranking, with heavy datasets optimized via hard negative pooling to enable faster evaluation while maintaining rankings consistent with JMTEB.",
    reference="https://huggingface.co/datasets/sbintuitions/JMTEB-lite",
    citation=r"""
@inproceedings{li_jmteb_2026,
  address = {Palma de Mallorca, Spain},
  author = {Li, Shengzhe and Ohagi, Masaya and Ri, Ryokan and Fukuchi, Akihiko and Shibata, Tomohide and Kawahara, Daisuke},
  booktitle = {Proceedings of the Fifteenth Language Resources and Evaluation Conference},
  doi = {10.63317/5ouzpv2f2f6k},
  month = may,
  pages = {7423--7434},
  publisher = {ELRA Language Resource Association},
  title = {{JMTEB} and {JMTEB}-lite: {J}apanese Massive Text Embedding Benchmark and Its Lightweight Version},
  url = {https://aclanthology.org/2026.lrec-1.588/},
  year = {2026},
}
""",
    contacts=["lsz05"],
)

KOVIDORE_V2 = Benchmark(
    name="KoViDoRe(v2)",
    version="v2",
    display_name="KoViDoRe",
    tasks=get_tasks(
        tasks=[
            "KoVidore2CybersecurityRetrieval",
            "KoVidore2EconomicRetrieval",
            "KoVidore2EnergyRetrieval",
            "KoVidore2HrRetrieval",
        ]
    ),
    description="Korean visual document retrieval across enterprise document domains including cybersecurity, economics, energy, and HR.",
    reference="https://github.com/whybe-choi/kovidore-data-generator",
    citation=r"""
@inproceedings{choi_kovidore_2026,
  address = {San Diego, USA},
  author = {Choi, Yongbin  and
Song, Yongwoo  and
Sung, Mujeen},
  booktitle = {Proceedings of the 2nd Workshop on Multimodal Augmented Generation via Multimodal Retrieval ({MAGM}a{R} 2026)},
  doi = {10.18653/v1/2026.magmar-main.11},
  editor = {Murray, Kenton  and
Kriz, Reno},
  isbn = {979-8-89176-425-5},
  month = jul,
  pages = {54--80},
  publisher = {Association for Computational Linguistics},
  title = {{K}o{V}i{D}o{R}e: A Benchmark for {K}orean Visual Document Retrieval},
  url = {https://aclanthology.org/2026.magmar-main.11/},
  year = {2026},
}
""",
)

VISRAG_RETRIEVAL = Benchmark(
    name="VisRAG Retrieval(v1)",
    version="v1",
    aliases=["VisRAG", "VisRAG Retrieval", "VisRag", "VisRAG(v1)"],
    display_name="VisRAG Retrieval",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                "VisRAGRetArxivQA",
                "VisRAGRetChartQA",
                "VisRAGRetInfoVQA",
                "VisRAGRetPlotQA",
                "VisRAGRetMPDocVQA",
                "VisRAGRetSlideVQA",
            ],
        )
    ),
    description="Visual retrieval augmented generation quality across document types including scientific papers, charts, infographics, plots, and multi-page documents.",
    reference="https://huggingface.co/collections/openbmb/visrag",
    citation=r"""
@inproceedings{yu_visrag_2025,
  archiveprefix = {arXiv},
  author = {Shi Yu and Chaoyue Tang and Bokai Xu and Junbo Cui and Junhao Ran and Yukun Yan and Zhenghao Liu and Shuo Wang and Xu Han and Zhiyuan Liu and Maosong Sun},
  booktitle = {The Thirteenth International Conference on Learning Representations},
  eprint = {2410.10594},
  title = {Vis{RAG}: Vision-based Retrieval-augmented Generation on Multi-modality Documents},
  url = {https://openreview.net/forum?id=zG459X3Xge},
  year = {2025},
}
""",
)

REAL_MM_RAG = Benchmark(
    name="REAL-MM-RAG(v1)",
    version="v1",
    aliases=["REAL-MM-RAG", "RealMMRAG"],
    display_name="REAL-MM-RAG",
    tasks=get_tasks(
        tasks=[
            "RealMMRAGFinReportRetrieval.v2",
            "RealMMRAGFinSlidesRetrieval.v2",
            "RealMMRAGTechReportRetrieval.v2",
            "RealMMRAGTechSlidesRetrieval.v2",
        ],
    ),
    description="Real-world multi-modal document retrieval over long financial and technical reports and slide decks rich in tables, charts and figures. Uses the original queries of the benchmark (no rephrasing).",
    reference="https://aclanthology.org/2025.acl-long.1528/",
    citation=r"""
@inproceedings{wasserman_real-mm-rag_2025,
  address = {Vienna, Austria},
  author = {Wasserman, Navve and Pony, Roi and Naparstek, Oshri and Goldfarb, Adi Raz and Schwartz, Eli and Barzelay, Udi and Karlinsky, Leonid},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2025.acl-long.1528},
  editor = {Che, Wanxiang and Nabende, Joyce and Shutova, Ekaterina and Pilehvar, Mohammad Taher},
  isbn = {979-8-89176-251-0},
  month = jul,
  pages = {31660--31683},
  publisher = {Association for Computational Linguistics},
  title = {{REAL}-{MM}-{RAG}: A Real-World Multi-Modal Retrieval Benchmark},
  url = {https://aclanthology.org/2025.acl-long.1528/},
  year = {2025},
}
""",
)

_MAEB_CITATION = """@misc{assadi_maeb_2026,
  archiveprefix = {arXiv},
  author = {Adnan El Assadi and Isaac Chung and Chenghao Xiao and Roman Solomatin and Animesh Jha and Rahul Chand and Silky Singh and Kaitlyn Wang and Ali Sartaz Khan and Marc Moussa Nasser and Sufen Fong and Pengfei He and Alan Xiao and Ayush Sunil Munot and Aditya Shrivastava and Artem Gazizov and Niklas Muennighoff and Kenneth Enevoldsen},
  eprint = {2602.16008},
  primaryclass = {cs.SD},
  title = {MAEB: Massive Audio Embedding Benchmark},
  url = {https://arxiv.org/abs/2602.16008},
  year = {2026},
}"""


# Named so MAEB(v1)'s "Benchmark Variant" CustomGrouping (below) can reuse
# it without depending on MAEB_AUDIO's own definition.
_MAEB_AUDIO_ONLY_TASKS = [
    # Any2AnyRetrieval (1)
    "JamAltArtistA2ARetrieval",
    # AudioClassification (11)
    "BeijingOpera",
    "BirdCLEF",
    "CREMA_D",
    "CommonLanguageAgeDetection",
    "GTZANGenre",
    "IEMOCAPGender",
    "MInDS14",
    "MridinghamTonic",
    "SIBFLEURS",
    "VoxCelebSA",
    "VoxPopuliLanguageID",
    # AudioClustering (3)
    "CREMA_DClustering",
    "VehicleSoundClustering",
    "VoxPopuliGenderClustering",
    # AudioPairClassification (3)
    "CREMADPairClassification",
    "NMSQAPairClassification",
    "VoxPopuliAccentPairClassification",
    # AudioReranking (1)
    "GTZANAudioReranking",
]

MAEB_AUDIO = Benchmark(
    name="MAEB(v1, audio-only)",
    version="v1",
    aliases=["MAEB(beta, audio-only)", "MAEB(audio-only)"],
    display_name="MAEB Audio-Only",
    icon="https://raw.githubusercontent.com/DennisSuitters/LibreICONS/master/svg/libre-gui-activity.svg",
    tasks=get_tasks(tasks=_MAEB_AUDIO_ONLY_TASKS),
    description="Audio-only embedding quality across classification, clustering, pair classification, reranking, and retrieval tasks.",
    reference=None,
    citation=_MAEB_CITATION,
    contacts=["AdnanElAssadi56", "isaac-chung", "KennethEnevoldsen", "Samoed"],
)
MAEB = Benchmark(
    name="MAEB(v1)",
    version="v1",
    aliases=["MAEB(beta)", "MAEB"],
    display_name="MAEB",
    icon="https://raw.githubusercontent.com/DennisSuitters/LibreICONS/master/svg/libre-gui-activity.svg",
    tasks=MTEBTasks(
        get_tasks(
            tasks=[
                # Any2AnyRetrieval (9)
                "ClothoT2ARetrieval",
                "CommonVoiceMini21T2ARetrieval",
                "FleursT2ARetrieval",
                "GigaSpeechT2ARetrieval",
                "JamAltArtistA2ARetrieval",
                "JamAltLyricA2TRetrieval",
                "MACST2ARetrieval",
                "SpokenSQuADT2ARetrieval",
                "UrbanSound8KT2ARetrieval",
                # AudioClassification (11)
                "BeijingOpera",
                "BirdCLEF",
                "CREMA_D",
                "CommonLanguageAgeDetection",
                "GTZANGenre",
                "IEMOCAPGender",
                "MInDS14",
                "MridinghamTonic",
                "SIBFLEURS",
                "VoxCelebSA",
                "VoxPopuliLanguageID",
                # AudioClustering (3)
                "CREMA_DClustering",
                "VehicleSoundClustering",
                "VoxPopuliGenderClustering",
                # AudioPairClassification (3)
                "CREMADPairClassification",
                "NMSQAPairClassification",
                "VoxPopuliAccentPairClassification",
                # AudioReranking (1)
                "GTZANAudioReranking",
                # AudioZeroshotClassification (2)
                "RavdessZeroshot",
                "SpeechCommandsZeroshotv0.02",
            ]
        )
        + (
            # AudioMultilabelClassification (1), curated only (noisy has uncurated labels)
            get_task("FSD2019Kaggle", hf_subsets=["curated"]),
        )
    ),
    description="Audio embedding quality across both audio-only and audio-text cross-modal tasks, spanning retrieval, classification, clustering, multilabel classification, pair classification, reranking, and zero-shot classification.",
    reference=None,
    citation=_MAEB_CITATION,
    contacts=["AdnanElAssadi56", "isaac-chung", "KennethEnevoldsen", "Samoed"],
    aggregations=(
        BenchmarkAggregation.MEAN_TASK,
        BenchmarkAggregation.MEAN_TASK_TYPE,
        BenchmarkAggregation.TASK_TYPES,
        CustomGrouping(
            name="Benchmark Variant",
            groups=(
                CustomGroup(
                    label="Audio-Only",
                    tasks=get_tasks(_MAEB_AUDIO_ONLY_TASKS),
                    description="This model's score restricted to audio only tasks. It is equivalent to MAEB(v1, audio-only).",
                ),
            ),
        ),
    ),
)


MVEB = Benchmark(
    name="MVEB(v1)",
    version="v1",
    aliases=["MVEB(beta)", "MVEB"],
    display_name="MVEB",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-video.svg",
    tasks=get_tasks(
        tasks=[
            # Any2AnyRetrieval (10)
            "AVMemeExamAT2VRetrieval",
            "ActivityNetCaptionsT2VRetrieval",
            "AudioCapsAVVA2TRetrieval",
            "AudioCapsAVVT2ARetrieval",
            "MSVDT2VRetrieval",
            "VALOR32KT2VARetrieval",
            "VATEXV2ARetrieval",
            "VATEXVA2TRetrieval",
            "VGGSoundAVA2VRetrieval",
            "YouCook2T2VARetrieval",
            # VideoCentricQA (1)
            "EgoSchemaVideoCentricQA",
            # VideoClassification (6)
            "AVEDatasetClassification",
            "AVMemeAudioVideoClassification",
            "BreakfastClassification",
            "Kinetics700VA",
            "RAVDESSAVClassification",
            "UCF101VideoAudioClassification",
            # VideoClustering (2)
            "MELDEmotionAudioVideoClustering",
            "MusicAVQACLSAudioVideoClustering",
            # VideoPairClassification (2)
            "HumanAnimalCartoonVAPairClassification",
            "MusicAVQAVAPairClassification",
            # VideoZeroshotClassification (2)
            "HMDB51ZeroShot",
            "WorldSenseAudioVideoZeroShot",
        ]
    ),
    description="Audio-visual video embedding quality across retrieval, classification, clustering, pair classification, zero-shot classification, and video-centric QA, with tasks selected to maximize coverage of audio-video joint modality inputs.",
    reference=None,
    citation=r"""
@inproceedings{assadi_mveb_2026,
  author = {Adnan El Assadi and Roman Solomatin and Isaac Chung and Chenghao Xiao and Deep Shah and Shriya Sudhakar and Ayush Sunil Munot and M{\'a}rton Kardos and Niklas Muennighoff and Kenneth Enevoldsen},
  booktitle = {The 2026 Conference on Empirical Methods in Natural Language Processing},
  title = {{MVEB}: Massive Video Embedding Benchmark},
  url = {https://openreview.net/forum?id=p5KyLtjRPo},
  year = {2026},
}
""",
    contacts=["AdnanElAssadi56", "isaac-chung", "KennethEnevoldsen", "Samoed"],
)


MVEB_TEXT_VIDEO = Benchmark(
    name="MVEB(text, video, v1)",
    version="v1",
    aliases=["MVEB(text, video, beta)", "MVEB(text, video)"],
    display_name="MVEB Video-Text",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-video.svg",
    tasks=get_tasks(
        tasks=[
            # Any2AnyRetrieval (8)
            "AVMemeExamT2VRetrieval",
            "ActivityNetCaptionsT2VRetrieval",
            "AudioCapsAVT2VRetrieval",
            "DiDeMoV2TRetrieval",
            "MSVDV2TRetrieval",
            "Panda70MT2VRetrieval",
            "VALOR32KT2VRetrieval",
            "VATEXT2VRetrieval",
            # VideoCentricQA (1)
            "OmniVideoBenchVideoCentricQA",
            # VideoClassification (4)
            "AVMemeVideoClassification",
            "BreakfastClassification",
            "Kinetics700V",
            "VGGSoundV",
            # VideoClustering (1)
            "RAVDESSVideoClustering",
            # VideoPairClassification (1)
            "HumanAnimalCartoonVPairClassification",
            # VideoZeroshotClassification (4)
            "Kinetics400ZeroShot",
            "MELDVideoZeroShot",
            "UCF101VideoZeroShotClassification",
            "WorldSenseVideoZeroShot",
        ]
    ),
    description="Text and video embedding quality across retrieval, classification, clustering, pair classification, zero-shot classification, and video-centric QA, for models without an audio encoder.",
    reference=None,
    citation=r"""
@inproceedings{assadi_mveb_2026,
  author = {Adnan El Assadi and Roman Solomatin and Isaac Chung and Chenghao Xiao and Deep Shah and Shriya Sudhakar and Ayush Sunil Munot and M{\'a}rton Kardos and Niklas Muennighoff and Kenneth Enevoldsen},
  booktitle = {The 2026 Conference on Empirical Methods in Natural Language Processing},
  title = {{MVEB}: Massive Video Embedding Benchmark},
  url = {https://openreview.net/forum?id=p5KyLtjRPo},
  year = {2026},
}
""",
    contacts=["AdnanElAssadi56", "isaac-chung", "KennethEnevoldsen", "Samoed"],
)


MVEB_VIDEO = Benchmark(
    name="MVEB(video, v1)",
    version="v1",
    aliases=["MVEB(video, beta)", "MVEB(video)"],
    display_name="MVEB Video-Only",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-gui-video.svg",
    tasks=get_tasks(
        tasks=[
            # VideoClassification (6)
            "AVMemeVideoClassification",
            "BreakfastClassification",
            "HMDB51Classification",
            "Kinetics600V",
            "MELDVideoClassification",
            "WorldSenseVideoClassification",
            # VideoPairClassification (3)
            "HumanAnimalCartoonVPairClassification",
            "MusicAVQAVPairClassification",
            "RAVDESSAVVPairClassification",
        ]
    ),
    description="Video-only embedding quality across classification and pair classification, for encoders without a text component. Retrieval, QA, and zero-shot tasks are excluded as they require a text encoder.",
    reference=None,
    citation=r"""
@inproceedings{assadi_mveb_2026,
  author = {Adnan El Assadi and Roman Solomatin and Isaac Chung and Chenghao Xiao and Deep Shah and Shriya Sudhakar and Ayush Sunil Munot and M{\'a}rton Kardos and Niklas Muennighoff and Kenneth Enevoldsen},
  booktitle = {The 2026 Conference on Empirical Methods in Natural Language Processing},
  title = {{MVEB}: Massive Video Embedding Benchmark},
  url = {https://openreview.net/forum?id=p5KyLtjRPo},
  year = {2026},
}
""",
    contacts=["AdnanElAssadi56", "isaac-chung", "KennethEnevoldsen", "Samoed"],
)

CoREB = Benchmark(
    name="CoREB(v1)",
    version="v1",
    aliases=["CoREB"],
    display_name="CoREB",
    icon="https://github.com/DennisSuitters/LibreICONS/raw/2d2172d15e3c6ca03c018629d60050e4b99e5c55/svg-color/libre-tech-electronics.svg",
    tasks=get_tasks(
        tasks=[
            "CorebC2TRetrieval",
            "CorebC2CRetrieval",
            "CorebT2CRetrieval",
            "CorebC2TReranking",
            "CorebC2CReranking",
            "CorebT2CReranking",
        ],
    ),
    description="Code embedding and reranking quality across code-to-text, text-to-code, and code-to-code retrieval tasks, using counterfactually rewritten problems in five programming languages to limit training data contamination.",
    reference="https://arxiv.org/abs/2605.04615",
    citation=r"""
@article{xue_retrieval_2026,
  author = {Xue, Siqiao and Liao, Zihan and Qin, Jin and Zhang, Ziyin and Mu, Yixiang and Zhou, Fan and Yu, Hang},
  journal = {arXiv preprint arXiv:2605.04615},
  title = {Beyond Retrieval: A Multitask Benchmark and Model for Code Search},
  url = {https://arxiv.org/abs/2605.04615},
  year = {2026},
}
""",
    contacts=["Geralt-Targaryen"],
)

BRIGHT_PRO = Benchmark(
    name="BRIGHT-Pro",
    display_name="BRIGHT-Pro",
    tasks=get_tasks(
        tasks=[
            "BrightProBiologyRetrieval",
            "BrightProEarthScienceRetrieval",
            "BrightProEconomicsRetrieval",
            "BrightProPsychologyRetrieval",
            "BrightProRoboticsRetrieval",
            "BrightProStackoverflowRetrieval",
            "BrightProSustainableLivingRetrieval",
        ],
    ),
    description="""Reasoning-intensive retrieval quality on real-world StackExchange questions, scored against multi-aspect gold evidence. Each query is paired with a long-form reference answer whose cited passages collectively cover several reasoning aspects, so retrievers are measured on surfacing an aspect-diverse evidence set rather than a single relevant passage. Extends BRIGHT with these aspect annotations for agentic search settings.""",
    reference="https://huggingface.co/datasets/yale-nlp/Bright-Pro",
    citation=r"""
@inproceedings{zhao_rethinking_2026,
  address = {San Diego, California, United States},
  author = {Zhao, Yilun and Wei, Jinbiao and Song, Tingyu and Zhang, Siyue and Zhao, Chen and Cohan, Arman},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2026.acl-long.1705},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-390-6},
  month = {jul},
  pages = {36776--36806},
  publisher = {Association for Computational Linguistics},
  title = {Rethinking Reasoning-Intensive Retrieval: Evaluating and Advancing Retrievers in Agentic Search Systems},
  url = {https://aclanthology.org/2026.acl-long.1705/},
  year = {2026},
}
""",
)
