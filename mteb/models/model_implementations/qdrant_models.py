from __future__ import annotations

from typing import TYPE_CHECKING

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_implementations.bge_models import bge_training_data
from mteb.models.model_implementations.stella_models import stella_en_400m
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.types import PromptType

if TYPE_CHECKING:
    from torch import Tensor
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import BatchedInput, EncodeKwargs

polaris_embed_base_en_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="Qdrant/polaris-embed-base-en-v1",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="ee6b9d527f5585f8bdd59ab92ae77847be84c496",
    release_date="2026-12-21",
    n_parameters=149014272,
    n_embedding_parameters=38682624,
    memory_usage_mb=568,
    embed_dim=[256, 512, 768],
    license="apache-2.0",
    max_tokens=8192,
    reference="https://huggingface.co/Qdrant/polaris-embed-base-en-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "ONNX", "safetensors"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    adapted_from="Alibaba-NLP/gte-modernbert-base",
    # Added to the training datasets inherited from adapted_from. Together, they
    # cover the MTEB overlap of the parent model, our fine-tuning, and the
    # declared data of the distillation teachers.
    training_datasets={
        "QuoraRetrieval",
        "ESCIReranking",
        "CodeSearchNet",
        "T2Reranking",
    },
)


class ConstellaEncoder(AbsEncoder):
    """Encode queries with FastEmbed and documents with the shared Stella checkpoint."""

    def __init__(self, model_name: str, revision: str, device: str | None = None):
        from fastembed import TextEmbedding
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        weights = (
            "model.onnx"
            if model_name == "Qdrant/constella-nano"
            else "model.safetensors"
        )
        path = snapshot_download(
            model_name, revision=revision, allow_patterns=["*.json", "*.txt", weights]
        )
        self.query_encoder = TextEmbedding(
            model_name, specific_model_path=path, threads=4
        )
        self.doc_encoder = SentenceTransformer(
            "NovaSearch/stella_en_400M_v5",
            revision="ffeb2b7ee715c226d4ffe5e4619f7dbb48624c20",
            device=device,
            trust_remote_code=True,
            config_kwargs={
                "unpad_inputs": False,
                "use_memory_efficient_attention": False,
            },
        )
        self.doc_encoder.max_seq_length = 512

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Tensor:
        import numpy as np
        import torch

        texts = [text for batch in inputs for text in batch["text"]]
        size = kwargs.get("batch_size", 32)
        if prompt_type == PromptType.query:
            vectors = np.stack(
                list(self.query_encoder.query_embed(texts, batch_size=size))
            )
            return torch.from_numpy(vectors).to(self.doc_encoder.device)
        if prompt_type == PromptType.document:
            return self.doc_encoder.encode(
                texts,
                normalize_embeddings=True,
                batch_size=size,
                convert_to_tensor=True,
                show_progress_bar=kwargs.get("show_progress_bar", False),
            )
        raise ValueError("Constella requires explicit query or document routing.")


def _constella_meta(
    name: str,
    revision: str,
    release_date: str,
    query_params: int,
    query_embedding_params: int,
    training: set[str],
) -> ModelMeta:
    return ModelMeta(
        name=name,
        revision=revision,
        loader=ConstellaEncoder,
        release_date=release_date,
        languages=["eng-Latn"],
        open_weights=True,
        use_instructions=False,
        model_type=["dense"],
        # Count both towers, including Stella's 1024-dimensional projection.
        n_parameters=435_188_736 + query_params,
        n_embedding_parameters=30_528 * 1024 + query_embedding_params,
        memory_usage_mb=None,
        max_tokens=512,
        embed_dim=1024,
        license="mit",
        similarity_fn_name=ScoringFunction.COSINE,
        framework=[
            "Sentence Transformers",
            "PyTorch",
            "ONNX" if name.endswith("nano") else "NumPy",
            "safetensors",
        ],
        reference="https://huggingface.co/" + name,
        adapted_from="NovaSearch/stella_en_400M_v5",
        training_datasets=set(stella_en_400m.training_datasets or ()) | training,
        public_training_code="https://github.com/Dylancouzon/asymmetric-dual-encoders",
        public_training_data=None,
        extra_requirements_groups=[
            "fastembed==0.10.0",
            "datasets==4.4.2",
            "sentence-transformers==5.7.0",
            "transformers==4.57.6",
        ],
    )


constella_zero = _constella_meta(
    name="Qdrant/constella-zero",
    revision="25629ba9cf0cdfb12fad6261a53039d1399bf1e5",
    release_date="2026-09-03",
    query_params=30_522 * 1024,
    query_embedding_params=30_522 * 1024,
    training={"FEVER", "NQ", "HotpotQA", "ESCIReranking", "MrTidyRetrieval"},
)
constella_nano = _constella_meta(
    name="Qdrant/constella-nano",
    revision="96014bfa02e64e8f0ce76f828d8e5a46ef7eb43b",
    release_date="2026-09-15",
    query_params=34_392_832,
    query_embedding_params=30_522 * 384,
    training=bge_training_data | {"NQ", "HotpotQA", "ESCIReranking", "MrTidyRetrieval"},
)
