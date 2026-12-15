"""Webtile Scavenge code retrieval embedding models."""

from __future__ import annotations

from mteb.models.model_implementations.google_embeddinggemma import (
    MULTILINGUAL_EVALUATED_LANGUAGES,
)
from mteb.models.model_implementations.google_gemini import GECKO_TRAINING_DATA
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

# Fine-tuned from google/embeddinggemma-2 (which inherits GECKO_TRAINING_DATA),
# plus decontaminated upstream CoIR train splits and lightonai/CodeEditSearchTrain.
# Only train splits were used (0 exact test query/doc hits across all 10 CoIR tasks);
# CodeSearchNetRetrieval is also declared as seen because CoIR CodeSearchNet shares
# its upstream source. CosQA was strictly excluded (100% zero-shot).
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
    languages=MULTILINGUAL_EVALUATED_LANGUAGES,
    open_weights=True,
    revision="c8c1c6375cff4b308ed33c04d1d816a5b2678fb6",
    release_date="2026-12-15",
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
    training_datasets=GECKO_TRAINING_DATA | _WEBTILE_CODE_TRAINING_DATA,
    adapted_from="google/embeddinggemma-2",
    superseded_by=None,
    similarity_fn_name=ScoringFunction.COSINE,
    memory_usage_mb=1034,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    extra_requirements_groups=["embeddinggemma"],
    contacts=["bokroxy"],
)
