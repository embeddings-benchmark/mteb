from __future__ import annotations

from mteb.benchmarks.benchmark import (
    Benchmark,
    BenchmarkAggregation,
    CustomGroup,
    CustomGrouping,
)
from mteb.get_tasks import MTEBTasks, get_task, get_tasks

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
