from __future__ import annotations

from typing import TYPE_CHECKING

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta
from mteb.types import OutputDType

if TYPE_CHECKING:
    from mteb.types import PromptType

param2_embedding_languages = [
    "eng-Latn",
    "asm-Beng",
    "ben-Beng",
    "brx-Deva",
    "doi-Deva",
    "gom-Deva",
    "guj-Gujr",
    "hin-Deva",
    "kan-Knda",
    "kas-Arab",
    "mai-Deva",
    "mal-Mlym",
    "mar-Deva",
    "mni-Mtei",
    "npi-Deva",
    "ory-Orya",
    "pan-Guru",
    "san-Deva",
    "sat-Olck",
    "snd-Deva",
    "tam-Taml",
    "tel-Telu",
    "urd-Arab",
]

param2_embedding_training_datasets = {
    "NQ",
    "MrTidyRetrieval",
    "SQuAD",
    "PAQ",
    # not in mteb
    # "BPCC-H-Wiki"
    # "BPCC-H-Daily"
    # + in-house data
}

# Task-family instructions from the "Footnote" section of the model card. All other tasks use the
# instruction that mteb defines for the task.
_SENTIMENT_REVIEW = "Classify the sentiment of the given review:"
_SENTIMENT_SOCIAL = "Classify the sentiment of the given social media post:"
_NEWS_TOPIC = "Classify the topic of the given news article:"

PARAM2_EMBEDDING_PROMPTS = {
    "SentimentAnalysisHindi": _SENTIMENT_REVIEW,
    "BengaliSentimentAnalysis": _SENTIMENT_REVIEW,
    "TweetSentimentClassification": _SENTIMENT_SOCIAL,
    "UrduRomanSentimentClassification": _SENTIMENT_SOCIAL,
    "GujaratiNewsClassification": _NEWS_TOPIC,
    "MalayalamNewsClassification": _NEWS_TOPIC,
    "NepaliNewsClassification": _NEWS_TOPIC,
    "PunjabiNewsClassification": _NEWS_TOPIC,
    "HindiDiscourseClassification": "Classify the discourse mode of the given text:",
}


def _instruction_template(
    instruction: str, prompt_type: PromptType | None = None
) -> str:
    # Mirrors `_format_instruction` in the model's modeling_param2_embedding.py: a trailing "." becomes ":".
    instruction = instruction.strip()
    if not instruction:
        return ""
    if not instruction.endswith(":"):
        instruction = instruction.strip(".") + ":"
    return instruction + " "


param2_embedding_1_4b = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=_instruction_template,
        apply_instruction_to_passages=True,
        max_seq_length=2048,
        prompts_dict=PARAM2_EMBEDDING_PROMPTS,
        trust_remote_code=True,
        model_kwargs={"dtype": OutputDType.BF16},
    ),
    name="bharatgenai/Param2-Embedding-1.4B",
    model_type=["dense"],
    languages=param2_embedding_languages,
    open_weights=True,
    revision="cba1c07aa46a054f97e8a9292e73f54c6a769f16",
    release_date="2026-12-15",
    n_parameters=1_420_918_784,
    n_embedding_parameters=262_144_000,
    memory_usage_mb=3064,
    embed_dim=[2048, 1024, 512, 256],
    license="apache-2.0",
    max_tokens=2048,
    reference="https://huggingface.co/bharatgenai/Param2-Embedding-1.4B",
    similarity_fn_name="cosine",
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=param2_embedding_training_datasets,
    extra_requirements_groups=["sentence-transformers>=6.3.0", "transformers>=4.57.0"],
)
