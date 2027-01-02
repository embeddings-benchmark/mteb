from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

if TYPE_CHECKING:
    from mteb.types import Array

# Distilled from EmbeddingGemma 2, so its declared training data carries over.
EMBEDDING_GEMMA_2_TRAINING_DATA = {
    "NQHardNegatives",
    "FEVERHardNegatives",
    "HotpotQAHardNegatives",
    "MIRACLRetrievalHardNegatives",
}

# Training splits of evaluation datasets used in the models' own training data.
OMNI_DEBERTA_TRAINING_DATA = EMBEDDING_GEMMA_2_TRAINING_DATA | {
    "DTD",
    "DTDZeroShot",
    "FER2013",
    "FER2013ZeroShot",
    "Food101Classification",
    "Food101ZeroShot",
    "StanfordCars",
    "StanfordCarsZeroShot",
    "StanfordCarsI2IRetrieval",
    "FGVCAircraft",
    "FGVCAircraftZeroShot",
    "OxfordPets",
    "OxfordPetsZeroShot",
    "SCIDOCS",
}

OMNI_DEBERTA_CITATION = """@misc{shtopko_omnideberta_2026,
  archiveprefix = {arXiv},
  author = {Shtopko, Mykhailo and Stepanov, Ihor and Vodianytskyi, Dmytro and Lukashov, Oleksandr},
  eprint = {2612.11176},
  primaryclass = {cs.CL},
  title = {{OmniDeBERTa}: Replacing Modality Towers with One Efficient Encoder that Embeds, Decides and Writes across Text, Images and Speech},
  url = {https://arxiv.org/abs/2612.11176},
  year = {2026},
}"""


def _query(name: str) -> str:
    return f"task: {name} | query: "


_DOCUMENT = "title: none | text: "

# The prompts of the models' config_sentence_transformers.json (one per task type).
_REPO_PROMPTS = {
    "BitextMining": _query("search result"),
    "Classification": _query("classification"),
    "Clustering": _query("clustering"),
    "MultilabelClassification": _query("classification"),
    "PairClassification": _query("sentence similarity"),
    "Reranking": _query("search result"),
    "Retrieval": _query("search result"),
    "Retrieval-query": _query("search result"),
    "Retrieval-document": _DOCUMENT,
    "STS": _query("sentence similarity"),
    "Summarization": _query("sentence similarity"),
    "query": _query("search result"),
    "document": _DOCUMENT,
}

# MTEB(eng, v2): tasks whose query instruction differs from the task-type prompt above.
_MTEB_TASK_INSTRUCTIONS = {
    "ArguAna": "sentence similarity",
    "Banking77Classification": "search result",
    "BIOSSES": "search result",
    "ClimateFEVERHardNegatives": "question answering",
    "FEVERHardNegatives": "question answering",
    "MindSmallReranking": "sentence similarity",
    "SprintDuplicateQuestions": "search result",
    "STS12": "search result",
    "STS22.v2": "search result",
}

# MIEB(lite) and MAEB(v1): text queries and zero-shot labels use "search result",
# text documents "sentence similarity". Images and audio clips get no prompt.
_MIEB_MAEB_TASKS = [
    # MIEB(lite)
    "AROCocoOrder",
    "AROFlickrOrder",
    "AROVisualAttribution",
    "AROVisualRelation",
    "BLINKIT2IMultiChoice",
    "CIFAR100ZeroShot",
    "CIRRIT2IHardNegatives",
    "CIRRIT2IRetrieval",
    "CUB200I2IRetrieval",
    "CVBenchCount",
    "CVBenchDepth",
    "CVBenchDistance",
    "CVBenchRelation",
    "Country211",
    "Country211ZeroShot",
    "DTD",
    "EuroSAT",
    "FER2013ZeroShot",
    "FGVCAircraftZeroShot",
    "Fashion200kI2TRetrieval",
    "Food101ZeroShot",
    "GTSRB",
    "HatefulMemesI2TRetrieval",
    "ImageCoDe",
    "ImageNetDog15Clustering",
    "InfoSeekIT2TRetrieval",
    "NIGHTSI2IRetrieval",
    "OVENIT2TRetrieval",
    "OxfordPets",
    "OxfordPetsZeroShot",
    "PatchCamelyon",
    "RESISC45",
    "RP2kI2IRetrieval",
    "STS13VisualSTS",
    "STS15VisualSTS",
    "SUN397",
    "StanfordCarsZeroShot",
    "TinyImageNetClustering",
    "VQA2IT2TRetrieval",
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreShiftProjectRetrieval",
    "VidoreSyntheticDocQAAIRetrieval",
    "VidoreTabfquadRetrieval",
    "VidoreTatdqaRetrieval",
    "VisualNewsI2TRetrieval",
    "VisualSTS-b-Multilingual",
    "VisualSTS17Multilingual",
    "WebQAT2ITRetrieval",
    "Winoground",
    "XM3600T2IRetrieval",
    "WITT2IRetrieval",
    # MAEB(v1)
    "BeijingOpera",
    "BirdCLEF",
    "CREMADPairClassification",
    "CREMA_D",
    "CREMA_DClustering",
    "ClothoT2ARetrieval",
    "CommonLanguageAgeDetection",
    "CommonVoiceMicro21T2ARetrieval",
    "CommonVoiceMini21T2ARetrieval",
    "FSD2019Kaggle",
    "FleursT2ARetrieval",
    "GTZANAudioReranking",
    "GTZANGenre",
    "GigaSpeechT2ARetrieval",
    "IEMOCAPGender",
    "JamAltArtistA2ARetrieval",
    "JamAltArtistA2ARetrieval.v2",
    "JamAltLyricA2TRetrieval",
    "MACST2ARetrieval",
    "MInDS14",
    "MridinghamTonic",
    "NMSQAPairClassification",
    "RavdessZeroshot",
    "SIBFLEURS",
    "SpeechCommandsZeroshotv0.02",
    "SpokenSQuADT2ARetrieval",
    "UrbanSound8KT2ARetrieval",
    "VehicleSoundClustering",
    "VoxCelebSA",
    "VoxPopuliAccentPairClassification",
    "VoxPopuliGenderClustering",
    "VoxPopuliLanguageID",
]


def _task_prompts() -> dict[str, str]:
    prompts = dict(_REPO_PROMPTS)
    for task, instruction in _MTEB_TASK_INSTRUCTIONS.items():
        prompts[task] = _query(instruction)
        prompts[f"{task}-query"] = _query(instruction)
        prompts[f"{task}-document"] = _DOCUMENT
    for task in _MIEB_MAEB_TASKS:
        prompts[task] = _query("search result")
        prompts[f"{task}-query"] = _query("search result")
        prompts[f"{task}-document"] = _query("sentence similarity")
    return prompts


OMNI_DEBERTA_PROMPTS = _task_prompts()


class OmniDebertaWrapper(SentenceTransformerEncoderWrapper):
    """SentenceTransformer wrapper for OmniDeBERTa (text, images and speech in one encoder).

    Plain strings are passed as ``{"text": s}``: otherwise sentence-transformers infers the
    modality of a string from its content and may load a path or URL in a text as an image
    or an audio clip.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("model_kwargs", {"dtype": "bfloat16"})
        super().__init__(
            model_name,
            revision=revision,
            trust_remote_code=True,
            **kwargs,
        )
        encode = self.model.encode

        def encode_as_text(
            inputs: object, *args: object, **encode_kwargs: object
        ) -> Array:
            if isinstance(inputs, str):
                inputs = {"text": inputs}
            elif isinstance(inputs, (list, tuple)):
                inputs = [{"text": x} if isinstance(x, str) else x for x in inputs]
            return encode(inputs, *args, **encode_kwargs)

        self.model.encode = encode_as_text


# Text path only (shared trunk, text expert and word embeddings), as MTEB(eng) runs it;
# the image and audio experts add 152.6M (300M), 77.0M (170M) and 39.2M (100M) parameters.
_COMMON = dict(
    loader=OmniDebertaWrapper,
    loader_kwargs=dict(model_prompts=OMNI_DEBERTA_PROMPTS),
    release_date="2026-12-10",
    languages=["eng-Latn"],
    n_embedding_parameters=32_793_600,
    max_tokens=8192,
    embed_dim=768,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Sentence Transformers"],
    similarity_fn_name="cosine",
    use_instructions=True,
    training_datasets=OMNI_DEBERTA_TRAINING_DATA,
    modalities=["text", "image", "audio"],
    model_type=["dense"],
    citation=OMNI_DEBERTA_CITATION,
    adapted_from="google/embeddinggemma-2",
)

omni_deberta_300m_embedder = ModelMeta(
    name="knowledgator/OmniDeBERTa-300M-A115M-Embedder",
    revision="fa5405e55b6d1e8c573df9c1e0edbd40b5da57b6",
    n_parameters=147_778_560,
    memory_usage_mb=564,
    reference="https://huggingface.co/knowledgator/OmniDeBERTa-300M-A115M-Embedder",
    **_COMMON,
)

omni_deberta_170m_embedder = ModelMeta(
    name="knowledgator/OmniDeBERTa-170M-A60M-Embedder",
    revision="b6ae7ed51451f52cef6136f57a69a348fe1ffe9b",
    n_parameters=91_075_584,
    memory_usage_mb=347,
    reference="https://huggingface.co/knowledgator/OmniDeBERTa-170M-A60M-Embedder",
    **_COMMON,
)

omni_deberta_100m_embedder = ModelMeta(
    name="knowledgator/OmniDeBERTa-100M-A30M-Embedder",
    revision="0df373b042907923adb8574310d908aeaac7cc6b",
    n_parameters=62_724_096,
    memory_usage_mb=239,
    reference="https://huggingface.co/knowledgator/OmniDeBERTa-100M-A30M-Embedder",
    **_COMMON,
)

omni_deberta_300m_base = ModelMeta(
    name="knowledgator/OmniDeBERTa-300M-A115M-Base",
    revision="967f6e9868485f53d7bfdb12bc5224a840fcacd1",
    n_parameters=147_778_560,
    memory_usage_mb=564,
    reference="https://huggingface.co/knowledgator/OmniDeBERTa-300M-A115M-Base",
    **_COMMON,
)
