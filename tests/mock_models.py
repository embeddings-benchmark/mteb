"""Mock models to be used for testing"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import torch
from sentence_transformers import (
    CrossEncoder,
    SentenceTransformer,
    SentenceTransformerModelCardData,
)
from torch import Tensor
from torch.utils.data import DataLoader

from mteb.abstasks.task_metadata import TaskMetadata
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.types import PromptType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from sentence_transformers.base.modality_types import (
        Modality,
        PairInput,
        SingleInput,
    )

    from mteb.types import (
        Array,
        BatchedInput,
        CorpusDatasetType,
        QueryDatasetType,
        RetrievalOutputType,
    )


class FixedResultsSearch:
    """A search model that returns the given results."""

    def __init__(self, output: RetrievalOutputType) -> None:
        self.mteb_model_meta = ModelMeta.create_empty()
        self.output = output

    def index(self, corpus: CorpusDatasetType, **kwargs: Any) -> None:
        pass

    def search(self, queries: QueryDatasetType, **kwargs: Any) -> RetrievalOutputType:
        return self.output


class RandomMultiVectorEncoder(AbsEncoder):
    """Expose the random ColBERT search baseline as an encoder for wrapper tests."""

    def __init__(self, baseline):
        self.baseline = baseline
        self.mteb_model_meta = baseline.mteb_model_meta

    def encode(self, inputs: DataLoader[BatchedInput], **kwargs: Any):
        return self.baseline._encode(inputs)


class MockSentenceTransformer(SentenceTransformer):
    """Ensure that data types not supported by the encoder are converted to the supported data type."""

    model_card_data = SentenceTransformerModelCardData(
        model_name="mock/MockSentenceTransformer",
    )
    prompts = {}

    def __init__(self):
        self._modules = {}
        self._similarity_fn_name = None

    def encode(  # noqa: PLR0913, PLR0917
        self,
        inputs: list[SingleInput] | SingleInput,
        prompt_name: str | None = None,
        prompt: str | None = None,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
        output_value: Literal["sentence_embedding", "token_embeddings"]
        | None = "sentence_embedding",
        precision: Literal["float32", "int8", "uint8", "binary", "ubinary"] = "float32",
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        device: str | list[str | torch.device] | None = None,
        normalize_embeddings: bool = False,
        truncate_dim: int | None = None,
        pool: dict[Literal["input", "output", "processes"], Any] | None = None,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> (
        list[Tensor] | np.ndarray | Tensor | dict[str, Tensor] | list[dict[str, Tensor]]
    ):
        rng_state = np.random.RandomState(42)
        return rng_state.randn(len(inputs), 10)

    @staticmethod
    def get_sentence_embedding_dimension() -> int:
        return 10

    def max_seq_length(self) -> int:
        return 10


class MockCrossEncoder(CrossEncoder):
    """Score input pairs deterministically without downloading weights."""

    def __init__(self, modalities: list[Modality] | None = None):
        from sentence_transformers import CrossEncoderModelCardData
        from transformers import BertConfig, BertForSequenceClassification

        config = BertConfig(
            vocab_size=10,
            hidden_size=8,
            num_hidden_layers=0,
            num_attention_heads=1,
        )
        config.name_or_path = "mock/MockCrossEncoder"
        config.num_labels = 1
        super().__init__(
            modules=[BertForSequenceClassification(config)],
            model_card_data=CrossEncoderModelCardData(model_name=config.name_or_path),
            device="cpu",
        )
        self._modalities = ["text"] if modalities is None else modalities

    @property
    def modalities(self) -> list[Modality]:
        return self._modalities

    def predict(
        self, inputs: Sequence[PairInput] | PairInput, *args: Any, **kwargs: Any
    ):
        return np.random.RandomState(42).rand(len(inputs))


class MockSentenceTransformersbf16Encoder(MockSentenceTransformer):
    model_card_data = SentenceTransformerModelCardData(
        model_name="mock/MockSentenceTransformersbf16Encoder",
    )

    def encode(  # noqa: PLR0913, PLR0917
        self,
        inputs: list[SingleInput] | SingleInput,
        prompt_name: str | None = None,
        prompt: str | None = None,
        batch_size: int = 32,
        show_progress_bar: bool | None = None,
        output_value: Literal["sentence_embedding", "token_embeddings"]
        | None = "sentence_embedding",
        precision: Literal["float32", "int8", "uint8", "binary", "ubinary"] = "float32",
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        device: str | list[str | torch.device] | None = None,
        normalize_embeddings: bool = False,
        truncate_dim: int | None = None,
        pool: dict[Literal["input", "output", "processes"], Any] | None = None,
        chunk_size: int | None = None,
        **kwargs: Any,
    ) -> (
        list[Tensor] | np.ndarray | Tensor | dict[str, Tensor] | list[dict[str, Tensor]]
    ):
        return torch.randn(len(inputs), 10, dtype=torch.bfloat16)


class MockSentenceTransformerWrapper(SentenceTransformerEncoderWrapper):
    def __init__(
        self,
        model: str | SentenceTransformer | CrossEncoder,
        revision: str | None = None,
        model_prompts: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        """Wrapper for SentenceTransformer models.

        Args:
            model: The SentenceTransformer model to use. Can be a string (model name), a SentenceTransformer model, or a CrossEncoder model.
            revision: The revision of the model to use.
            model_prompts: A dictionary mapping task names to prompt names.
                First priority is given to the composed prompt of task name + prompt type (query or document), then to the specific task prompt,
                then to the composed prompt of task type + prompt type, then to the specific task type prompt,
                and finally to the specific prompt type.
            **kwargs: Additional arguments to pass to the SentenceTransformer model.
        """
        if isinstance(model, str):
            self.model = SentenceTransformer(
                model, revision=revision, trust_remote_code=True, **kwargs
            )
        else:
            self.model = model
        # same as SentenceTransformerEncoderWrapper, but removed validation of task names in model_prompts
        if (
            model_prompts is None
            and hasattr(self.model, "prompts")
            and len(self.model.prompts) > 0
        ):
            model_prompts = self.model.prompts
        elif model_prompts is not None and hasattr(self.model, "prompts"):
            self.model.prompts = model_prompts
        self.model_prompts = model_prompts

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
        prompt_name = self.get_prompt_name(task_metadata, prompt_type)

        embeddings = self.model.encode(
            inputs,
            prompt_name=prompt_name,
            **kwargs,  # sometimes in kwargs can be return_tensors=True
        )
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().detach().float().numpy()
        return embeddings
