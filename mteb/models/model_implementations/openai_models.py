from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from openai import OpenAI
    from openai.types import CreateEmbeddingResponse
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

logger = logging.getLogger(__name__)


class OpenAIModel(AbsEncoder):
    default_embed_dims: ClassVar[dict[str, int]] = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        model_name: str,
        max_tokens: int,
        tokenizer_name: str = "cl100k_base",
        embed_dim: int | None = None,
        client: OpenAI | None = None,
        **kwargs: Any,
    ) -> None:
        """Wrapper for OpenAIs embedding API.

        To handle documents larger than 8191 tokens, we truncate the document to the specified sequence length. If the document is empty we return a zero vector.
        """
        import tiktoken
        from openai import OpenAI

        self._client = OpenAI() if client is None else client
        self.model_name = model_name.split("/")[-1].split(" ")[0]  # noqa: PLC0207

        if embed_dim is None:
            if self.model_name not in self.default_embed_dims:
                raise ValueError(
                    f"Model {self.model_name} does not have a default embed_dim. Please provide an embedding dimension."
                )
            self._embed_dim = self.default_embed_dims[self.model_name]
        else:
            self._embed_dim = embed_dim

        self._max_tokens = max_tokens
        self._encoding = tiktoken.get_encoding(tokenizer_name)

    def truncate_text_tokens(self, text: str) -> str:
        """Truncate a string to have `max_tokens` according to the given encoding.

        Args:
            text: The input string to truncate.

        Returns:
            The truncated string.
        """
        truncated_sentence = self._encoding.encode_ordinary(text)[: self._max_tokens]
        return self._encoding.decode(truncated_sentence)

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
        from openai import NotGiven

        sentences = [text for batch in inputs for text in batch["text"]]

        mask_sents = [(i, t) for i, t in enumerate(sentences) if t.strip()]
        mask, no_empty_sent = (
            list(zip(*mask_sents, strict=True)) if mask_sents else ([], [])
        )
        trimmed_sentences = []
        for sentence in no_empty_sent:
            encoded_sentence = self._encoding.encode_ordinary(sentence)
            if len(encoded_sentence) > self._max_tokens:
                truncated_sentence = self.truncate_text_tokens(sentence)
                trimmed_sentences.append(truncated_sentence)
            else:
                trimmed_sentences.append(sentence)

        max_batch_size = kwargs.get("batch_size", 2048)
        sublists = [
            trimmed_sentences[i : i + max_batch_size]
            for i in range(0, len(trimmed_sentences), max_batch_size)
        ]

        show_progress_bar = (
            False
            if "show_progress_bar" not in kwargs
            else kwargs.pop("show_progress_bar")
        )

        no_empty_embeddings = []

        # Set dimensions only for models that support it
        dimensions = (
            self._embed_dim or NotGiven()
            if self.model_name != "text-embedding-ada-002"
            else NotGiven()
        )
        default_kwargs = dict(
            model=self.model_name,
            encoding_format="float",
            dimensions=dimensions,
        )

        for sublist in tqdm(sublists, leave=False, disable=not show_progress_bar):
            try:
                response = self._client.embeddings.create(
                    input=sublist, **default_kwargs
                )
            except Exception as e:
                # Sleep due to too many requests
                logger.info("Sleeping for 10 seconds due to error: %s", e)
                import time

                time.sleep(10)
                try:
                    response = self._client.embeddings.create(
                        input=sublist, **default_kwargs
                    )
                except Exception as e:
                    logger.info("Sleeping for 60 seconds due to error: %s", e)
                    time.sleep(60)
                    response = self._client.embeddings.create(
                        input=sublist, **default_kwargs
                    )
            no_empty_embeddings.extend(self._to_numpy(response))

        no_empty_embeddings = np.array(no_empty_embeddings)

        all_embeddings = np.zeros((len(sentences), self._embed_dim), dtype=np.float32)
        if len(mask) > 0:
            mask = np.array(mask, dtype=int)
            all_embeddings[mask] = no_empty_embeddings
        return all_embeddings

    def _to_numpy(  # noqa: PLR6301
        self, embedding_response: CreateEmbeddingResponse
    ) -> NDArray[np.floating]:
        return np.array([e.embedding for e in embedding_response.data])


text_embedding_3_small = ModelMeta(
    name="openai/text-embedding-3-small",
    model_type=["dense"],
    revision="3",
    release_date="2024-01-25",
    languages=None,  # supported languages not specified
    loader=OpenAIModel,  # type: ignore[call-arg]
    loader_kwargs=dict(
        tokenizer_name="cl100k_base",
        max_tokens=8191,
    ),
    max_tokens=8191,
    embed_dim=1536,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://openai.com/index/new-embedding-models-and-api-updates/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,  # assumed
    training_datasets=None,
    extra_requirements_groups=["openai>=1.41.0", "tiktoken>=0.8.0"],
)
text_embedding_3_large = ModelMeta(
    name="openai/text-embedding-3-large",
    model_type=["dense"],
    revision="3",
    release_date="2024-01-25",
    languages=None,  # supported languages not specified
    loader=OpenAIModel,  # type: ignore[call-arg]
    loader_kwargs=dict(
        tokenizer_name="cl100k_base",
        max_tokens=8191,
    ),
    max_tokens=8191,
    embed_dim=3072,
    open_weights=False,
    reference="https://openai.com/index/new-embedding-models-and-api-updates/",
    framework=["API"],
    use_instructions=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    public_training_code=None,
    public_training_data=None,  # assumed
    training_datasets=None,
    license=None,
    similarity_fn_name=None,
    extra_requirements_groups=["openai>=1.41.0", "tiktoken>=0.8.0"],
)
text_embedding_ada_002 = ModelMeta(
    name="openai/text-embedding-ada-002",
    model_type=["dense"],
    revision="3",
    release_date="2022-12-15",
    languages=None,  # supported languages not specified
    loader=OpenAIModel,  # type: ignore[call-arg]
    loader_kwargs=dict(
        tokenizer_name="cl100k_base",
        max_tokens=8191,
    ),
    reference="https://openai.com/index/new-and-improved-embedding-model/",
    max_tokens=8191,
    embed_dim=1536,
    open_weights=False,
    framework=["API"],
    use_instructions=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    public_training_code=None,
    public_training_data=None,  # assumed
    training_datasets=None,
    license=None,
    similarity_fn_name=None,
    extra_requirements_groups=["openai>=1.41.0", "tiktoken>=0.8.0"],
)

text_embedding_3_small_512 = ModelMeta(
    name="openai/text-embedding-3-small (embed_dim=512)",
    model_type=["dense"],
    revision="3",
    release_date="2024-01-25",
    languages=None,  # supported languages not specified
    loader=OpenAIModel,
    loader_kwargs=dict(
        tokenizer_name="cl100k_base",
        max_tokens=8191,
        embed_dim=512,
    ),
    max_tokens=8191,
    embed_dim=512,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://openai.com/index/new-embedding-models-and-api-updates/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,  # assumed
    training_datasets=None,
    extra_requirements_groups=["openai>=1.41.0", "tiktoken>=0.8.0"],
)

text_embedding_3_large_512 = ModelMeta(
    name="openai/text-embedding-3-large (embed_dim=512)",
    model_type=["dense"],
    revision="3",
    release_date="2024-01-25",
    languages=None,  # supported languages not specified
    loader=OpenAIModel,
    loader_kwargs=dict(
        tokenizer_name="cl100k_base",
        max_tokens=8191,
        embed_dim=512,
    ),
    max_tokens=8191,
    embed_dim=512,
    open_weights=False,
    reference="https://openai.com/index/new-embedding-models-and-api-updates/",
    framework=["API"],
    use_instructions=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    public_training_code=None,
    public_training_data=None,  # assumed
    training_datasets=None,
    license=None,
    similarity_fn_name=None,
    extra_requirements_groups=["openai>=1.41.0", "tiktoken>=0.8.0"],
)
