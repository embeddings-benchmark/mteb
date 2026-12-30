import importlib
from pathlib import Path

from mteb.benchmarks.benchmark import Benchmark
from mteb.benchmarks.benchmarks.audio_video import (
    MAEB,
    MAEB_AUDIO,
    MVEB,
    MVEB_TEXT_VIDEO,
    MVEB_VIDEO,
)
from mteb.benchmarks.benchmarks.code import (
    CODE_RAG,
    CoIR,
    CoREB,
    MTEB_code,
)
from mteb.benchmarks.benchmarks.domain import (
    BUILT_MTEB,
    CHEMTEB,
    CHEMTEB_V1_1,
    MTEB_RETRIEVAL_LAW,
    MTEB_RETRIEVAL_MEDICAL,
    R2MED,
)
from mteb.benchmarks.benchmarks.image import (
    JINA_VDR,
    KOVIDORE_V2,
    MIEB_ENG,
    MIEB_IMG,
    MIEB_LITE,
    MIEB_MULTILINGUAL,
    REAL_MM_RAG,
    VIDORE,
    VIDORE_V2,
    VIDORE_V3,
    VIDORE_V3_1,
    VIDORE_V3_1_RERANKING,
    VISRAG_RETRIEVAL,
    VISUAL_DOCUMENT_RETRIEVAL,
)
from mteb.benchmarks.benchmarks.retrieval import (
    BEIR,
    BRIGHT,
    BRIGHT_LONG,
    BRIGHT_PRO,
    BRIGHT_V1_1,
    LMEB,
    LONG_EMBED,
    MTEB_RETRIEVAL_WITH_DOMAIN_INSTRUCTIONS,
    MTEB_RETRIEVAL_WITH_INSTRUCTIONS,
    NANOBEIR,
    NANOBEIR_EXTENDED,
    RAR_b,
)
from mteb.benchmarks.benchmarks.rteb_benchmarks import (
    RTEB_CODE,
    RTEB_ENGLISH,
    RTEB_FINANCE,
    RTEB_FRENCH,
    RTEB_GERMAN,
    RTEB_HEALTHCARE,
    RTEB_JAPANESE,
    RTEB_LEGAL,
    RTEB_MAIN,
)
from mteb.benchmarks.benchmarks.text_language import (
    BEIR_NL,
    BEIR_PL,
    C_MTEB,
    ENCODECHKA,
    FA_MTEB,
    FA_MTEB_2,
    JMTEB_LITE_V1,
    JMTEB_V2,
    MTEB_AFRICA,
    MTEB_AFRICA_LITE,
    MTEB_DEU,
    MTEB_EN,
    MTEB_ENG_CLASSIC,
    MTEB_EU,
    MTEB_FRA,
    MTEB_INDIC,
    MTEB_JPN,
    MTEB_KOR,
    MTEB_KOR_V2,
    MTEB_MAIN_RU,
    MTEB_NL,
    MTEB_POL,
    MTEB_PT,
    MTEB_SLK,
    MTEB_SPA,
    MTEB_THA,
    RU_SCI_BENCH,
    SEB,
    VN_MTEB,
    MTEB_EU_v1_1,
    MTEB_MAIN_RU_v1_1,
    SEB_v1_1,
)
from mteb.benchmarks.benchmarks.text_multilingual import (
    HUME,
    MTEB_MINERS_BITEXT_MINING,
    MTEB_multilingual_v1,
    MTEB_multilingual_v2,
    MTEB_multilingual_v2_1,
    MTEB_multilingual_v2_2,
)

__all__ = [
    "BEIR",
    "BEIR_NL",
    "BEIR_PL",
    "BRIGHT",
    "BRIGHT_LONG",
    "BRIGHT_PRO",
    "BRIGHT_V1_1",
    "BUILT_MTEB",
    "CHEMTEB",
    "CHEMTEB_V1_1",
    "CODE_RAG",
    "C_MTEB",
    "ENCODECHKA",
    "FA_MTEB",
    "FA_MTEB_2",
    "HUME",
    "HUME",
    "JINA_VDR",
    "JMTEB_LITE_V1",
    "JMTEB_V2",
    "KOVIDORE_V2",
    "LMEB",
    "LONG_EMBED",
    "MAEB",
    "MAEB_AUDIO",
    "MIEB_ENG",
    "MIEB_IMG",
    "MIEB_LITE",
    "MIEB_MULTILINGUAL",
    "MTEB_AFRICA",
    "MTEB_AFRICA_LITE",
    "MTEB_DEU",
    "MTEB_EN",
    "MTEB_ENG_CLASSIC",
    "MTEB_EU",
    "MTEB_FRA",
    "MTEB_INDIC",
    "MTEB_JPN",
    "MTEB_KOR",
    "MTEB_KOR_V2",
    "MTEB_MAIN_RU",
    "MTEB_MINERS_BITEXT_MINING",
    "MTEB_NL",
    "MTEB_POL",
    "MTEB_PT",
    "MTEB_RETRIEVAL_LAW",
    "MTEB_RETRIEVAL_MEDICAL",
    "MTEB_RETRIEVAL_WITH_DOMAIN_INSTRUCTIONS",
    "MTEB_RETRIEVAL_WITH_INSTRUCTIONS",
    "MTEB_SLK",
    "MTEB_SPA",
    "MTEB_THA",
    "MVEB",
    "MVEB_TEXT_VIDEO",
    "MVEB_VIDEO",
    "NANOBEIR",
    "NANOBEIR_EXTENDED",
    "R2MED",
    "REAL_MM_RAG",
    "RTEB_CODE",
    "RTEB_ENGLISH",
    "RTEB_FINANCE",
    "RTEB_FRENCH",
    "RTEB_GERMAN",
    "RTEB_HEALTHCARE",
    "RTEB_JAPANESE",
    "RTEB_LEGAL",
    "RTEB_MAIN",
    "RU_SCI_BENCH",
    "SEB",
    "VIDORE",
    "VIDORE_V2",
    "VIDORE_V3",
    "VIDORE_V3_1",
    "VIDORE_V3_1_RERANKING",
    "VISRAG_RETRIEVAL",
    "VISUAL_DOCUMENT_RETRIEVAL",
    "VN_MTEB",
    "CoIR",
    "CoREB",
    "MTEB_EU_v1_1",
    "MTEB_MAIN_RU_v1_1",
    "MTEB_code",
    "MTEB_multilingual_v1",
    "MTEB_multilingual_v2",
    "MTEB_multilingual_v2_1",
    "MTEB_multilingual_v2_2",
    "RAR_b",
    "SEB_v1_1",
]


def get_all_benchmark_objects() -> list[Benchmark]:
    """Import all Benchmark objects from all modules in the benchmarks package."""
    benchmark_objects = []

    package_dir = Path(__file__).parent

    for file_path in sorted(package_dir.glob("*.py")):
        if file_path.name == "__init__.py":
            continue

        module = importlib.import_module(f".{file_path.stem}", package=__name__)

        for attr_name in dir(module):
            attr = getattr(module, attr_name)

            if isinstance(attr, Benchmark):
                benchmark_objects.append(attr)

    return benchmark_objects


# build a registry of all benchmark objects
BENCHMARK_REGISTRY: dict[str, Benchmark] = {
    benchmark.name: benchmark for benchmark in get_all_benchmark_objects()
}
