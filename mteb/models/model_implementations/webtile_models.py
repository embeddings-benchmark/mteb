"""Webtile Scavenge code retrieval embedding models."""

from __future__ import annotations

from mteb.languages import PROGRAMMING_LANGS
from mteb.models.model_implementations.google_gemini import GECKO_TRAINING_DATA
from mteb.models.model_implementations.mixedbread_ai_models import (
    mixedbread_training_data,
)
from mteb.models.model_implementations.papr_models import (
    papr_embed_code_4b_training_datasets,
)
from mteb.models.model_implementations.qwen3_models import (
    training_data as qwen3_embedding_training_data,
)
from mteb.models.model_implementations.qwen3_reranker import (
    qwen3_reranker_training_data,
)
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

# Fine-tuned from google/embeddinggemma-2 (GECKO_TRAINING_DATA) on decontaminated
# upstream CoIR train splits, lightonai/CodeEditSearchTrain, and private non-MTEB
# product retrieval pairs (no direct CosQA data; CodeSearchNetRetrieval is declared
# as seen because CoIR CodeSearchNet shares its upstream source). Revision v1
# distilled from papr-ai/papr-embed-code-1-4b and mixedbread-ai/mxbai-rerank-base-v2;
# revision v2 further distills from Qwen/Qwen3-Embedding-8B,
# papr-ai/papr-embed-code-1-4b, and Qwen/Qwen3-Reranker-4B. All teachers' declared
# training_datasets are inherited below.
_WEBTILE_CODE_TRAINING_DATA = {
    "AppsRetrieval",
    "COIRCodeSearchNetRetrieval",
    "CodeEditSearchRetrieval",
    "CodeFeedbackMT",
    "CodeFeedbackST",
    "CodeSearchNetCCRetrieval",
    "CodeSearchNetRetrieval",
    "CodeTransOceanContest",
    "CodeTransOceanDL",
    "StackOverflowQA",
    "SyntheticText2SQL",
}

WEBTILE_SCAVENGE_LANGUAGES = [
    "eng-Latn",
    *(f"{lang}-Code" for lang in PROGRAMMING_LANGS),
]

WEBTILE_SCAVENGE_PROMPTS = {
    "query": "task: code retrieval | query: ",
    "document": "title: none | text: ",
}

webtile_scavenge_270m = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,  # type: ignore[call-arg]
    loader_kwargs={
        "model_prompts": WEBTILE_SCAVENGE_PROMPTS,
        "model_kwargs": {"dtype": OutputDType.BF16},
    },
    name="webtile/scavenge-270m",
    model_type=["dense"],
    languages=WEBTILE_SCAVENGE_LANGUAGES,
    open_weights=True,
    revision="fa7f91379da1ae834e0f7222f8ae8827ef52f310",
    release_date="2026-12-28",
    n_parameters=271_002_624,
    n_embedding_parameters=134_217_728,
    embed_dim=[768, 512, 256, 128],
    max_tokens=8192,
    license="apache-2.0",
    reference="https://huggingface.co/webtile/scavenge-270m",
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code="https://github.com/webtile-oss/focus",
    public_training_data=None,
    training_datasets=(
        GECKO_TRAINING_DATA
        | _WEBTILE_CODE_TRAINING_DATA
        | papr_embed_code_4b_training_datasets
        | mixedbread_training_data
        | qwen3_embedding_training_data
        | qwen3_reranker_training_data
    ),
    adapted_from="google/embeddinggemma-2",
    superseded_by=None,
    similarity_fn_name=ScoringFunction.COSINE,
    memory_usage_mb=1034,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    extra_requirements_groups=["transformers>=4.56.0"],
    contacts=["bokroxy"],
)
