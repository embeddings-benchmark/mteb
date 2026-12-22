from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta
from mteb.types import OutputDType, PromptType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput

PARAM2_EMBEDDING_CITATION = r"""@misc{bharatgen_param2-embedding_2026,
  author = {{BharatGen}},
  howpublished = {\url{https://huggingface.co/bharatgenai/Param2-Embedding-1.4B}},
  title = {Param2-Embedding-1.4B: Text Embeddings for English and 22 Indian Languages},
  year = {2026},
}"""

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


class Param2EmbeddingWrapper(AbsEncoder):
    """Wrapper for Param2-Embedding, which formats and pools its inputs in the `encode` method of its remote code."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        max_length: int = 2048,
        apply_instruction_to_passages: bool = True,
        prompts_dict: dict[str, str] | None = None,
        torch_dtype: str = OutputDType.BF16,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.max_length = max_length
        self.apply_instruction_to_passages = apply_instruction_to_passages
        self.prompts_dict = prompts_dict
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
        )
        self.model = (
            AutoModel.from_pretrained(
                model_name,
                revision=revision,
                trust_remote_code=True,
                dtype=OutputDType(torch_dtype).get_dtype(),
                **kwargs,
            )
            .to(device)
            .eval()
        )

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        import torch

        instruction: str | None = self.get_instruction(task_metadata, prompt_type)
        if (
            prompt_type == PromptType.document
            and not self.apply_instruction_to_passages
        ):
            instruction = None

        embeddings = []
        for batch in tqdm(
            inputs,
            desc="Encoding",
            disable=not kwargs.get("show_progress_bar", True),
        ):
            texts = batch["text"]
            # The model's own `encode` builds BOS + "<instruction>: " + text and pools only the text tokens.
            embeddings.append(
                self.model.encode(
                    texts,
                    self.tokenizer,
                    instruction=instruction or None,
                    batch_size=len(texts),
                    max_length=self.max_length,
                )
            )
        return torch.cat(embeddings).numpy()


param2_embedding_1_4b = ModelMeta(
    loader=Param2EmbeddingWrapper,
    loader_kwargs=dict(
        prompts_dict=PARAM2_EMBEDDING_PROMPTS,
        apply_instruction_to_passages=True,
        torch_dtype=OutputDType.BF16,
    ),
    name="bharatgenai/Param2-Embedding-1.4B",
    model_type=["dense"],
    languages=param2_embedding_languages,
    open_weights=True,
    revision="f7d69d03ab057285bdf9dade1be696744984f754",
    release_date="2026-12-15",
    n_parameters=1_420_918_784,
    n_embedding_parameters=262_144_000,
    memory_usage_mb=3064,
    embed_dim=[2048, 1024, 512, 256],
    license="apache-2.0",
    max_tokens=2048,
    reference="https://huggingface.co/bharatgenai/Param2-Embedding-1.4B",
    similarity_fn_name="cosine",
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=param2_embedding_training_datasets,
    extra_requirements_groups=["transformers>=4.57.0"],
    citation=PARAM2_EMBEDDING_CITATION,
)
