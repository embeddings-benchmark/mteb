"""mteb entry for ibm-granite/granite-embedding-748m-vision-r2.

The checkpoint is a sentence-transformers 6 ``MultiVectorEncoder`` with two heads, computed in one
forward pass. ``GraniteEmbeddingVisionR2`` loads it once and returns the head chosen by
``vector_type``:
- ``"multi_vector"`` (default): 128-d token vectors scored with MaxSim. These are the leaderboard
  results.
- ``"single_vector"``: the 768-d ``[CLS]`` vector scored with cosine similarity; its results are
  saved as an experiment of the same model.

Example::

    import mteb

    model = mteb.get_model("ibm-granite/granite-embedding-748m-vision-r2", vector_type="multi_vector")  # or "single_vector"
    tasks = mteb.get_tasks(tasks=["VidoreDocVQARetrieval"])
    results = mteb.evaluate(
        model,
        tasks,
        encode_kwargs={"batch_size": 32},
    )
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_implementations.ibm_granite_models import (
    GRANITE_R2_LANGUAGES,
    granite_multilingual_r2_training_data,
)
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    _capture_scoring_device,
    _concatenate_ragged_batches,
    _encode_batches,
    _load_token_pooling,
    _multi_vector_similarity,
    _select_encode_function,
    _setup_modality_collator,
)
from mteb.types import OutputDType

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType

REVISION = "7998c8b63ecc66aa266005eff1bba8b920c1b2d5"

GRANITE_VISION_R2_CITATION = """@misc{awasthy_granite_2026a,
      title={Granite Embedding Vision R2},
      author={Parul Awasthy and Yahan Yang and Aashka Trivedi and Ken Barker and Yushu Yang and Martin Franz and Yulong Li and Bhavani Iyer and Todd Ward and Radu Florian},
      year={2026},
      eprint={2611.35217},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2611.35217},
}"""

# Languages of the visual training data (the model card's list); queries also inherit the
# languages of the text encoder, granite-embedding-311m-multilingual-r2.
_VISUAL_LANGUAGES = [
    "ara-Arab",
    "ben-Beng",
    "deu-Latn",
    "eng-Latn",
    "spa-Latn",
    "fra-Latn",
    "guj-Gujr",
    "hin-Deva",
    "ita-Latn",
    "jpn-Jpan",
    "kan-Knda",
    "kor-Hang",
    "mal-Mlym",
    "mar-Deva",
    "ory-Orya",
    "pan-Guru",
    "por-Latn",
    "rus-Cyrl",
    "san-Deva",
    "tam-Taml",
    "tel-Telu",
    "tha-Thai",
    "zho-Hans",
]
GRANITE_VISION_R2_LANGUAGES = sorted(set(GRANITE_R2_LANGUAGES) | set(_VISUAL_LANGUAGES))

GRANITE_VISION_R2_TRAINING_DATA = (
    # Public datasets used in distillation, plus the benchmarks built on the same sources.
    # Text retrieval data shared with granite-embedding-311m-multilingual-r2, which the text tower
    # is initialized from and merged back with.
    granite_multilingual_r2_training_data
    | {
        "ibm-granite/ChartNet",
        "junyoung-00/ChartCap",
        "ibm-research/REAL-MM-RAG_FinTabTrainSet",
        # VisRAG-Ret-Train-In-domain-data, keeping only its MP-DocVQA, PlotQA and SlideVQA parts.
        "VisRAGRetMPDocVQA",
        "VisRAGRetPlotQA",
        "VisRAGRetSlideVQA",
        "VidoreDocVQARetrieval",
        # JDocQA train split.
        "JinaVDRJDocQARetrieval",
        # REAL-MM-RAG FinTab train set.
        "RealMMRAGFinReportRetrieval",
        # T2Ranking (zh) and WikiSQL in the text mix.
        "T2Retrieval",
        "WikiSQLRetrieval",
    }
)


class GraniteEmbeddingVisionR2(AbsEncoder):
    """Encode either head of the granite-embedding-748m-vision-r2 MultiVectorEncoder checkpoint.

    Both heads come from one forward pass (``output_value=None``): ``token_embeddings`` for the
    multi-vector head and ``sentence_embedding`` (the L2-normalized ``[CLS]`` vector) for the
    single-vector head. The checkpoint must be loaded with ``MultiVectorEncoder``:
    ``SentenceTransformer`` silently converts it and drops the multi-vector head.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        *,
        vector_type: Literal["single_vector", "multi_vector"] = "multi_vector",
        token_pooling: Literal["HierarchicalTokenPooling"] | None = None,
        token_pooling_args: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        from sentence_transformers import MultiVectorEncoder

        if vector_type not in {"single_vector", "multi_vector"}:
            raise ValueError(f"Unknown vector_type {vector_type!r}.")
        if vector_type == "single_vector" and token_pooling is not None:
            raise ValueError("Token pooling requires the multi_vector head.")
        if token_pooling_args is not None and token_pooling is None:
            raise ValueError("Token pooling args passed without `token_pooling`.")

        self.vector_type = vector_type
        self.token_pooling = (
            _load_token_pooling(token_pooling, token_pooling_args or {})
            if token_pooling is not None
            else None
        )
        self.model = MultiVectorEncoder(
            model_name, revision=revision, device=device, **kwargs
        )
        # Captured now: a multi-process pool later moves the model to the CPU
        self._scoring_device = _capture_scoring_device(self.model)
        self._mteb_model_meta: ModelMeta | None = None

    @property
    def mteb_model_meta(self) -> ModelMeta | None:
        return self._mteb_model_meta

    @mteb_model_meta.setter
    def mteb_model_meta(self, meta: ModelMeta | None) -> None:
        if meta is None:
            self._mteb_model_meta = None
            return
        if self.vector_type == "single_vector":
            update: dict[str, Any] = {
                "embed_dim": 768,
                "model_type": ["dense"],
                "similarity_fn_name": ScoringFunction.COSINE,
            }
        else:
            # The default head: drop vector_type so its results stay in the plain revision
            # folder, which the leaderboard reads.
            experiment_kwargs = dict(meta.experiment_kwargs or {})
            experiment_kwargs.pop("vector_type", None)
            update = {"experiment_kwargs": experiment_kwargs or None}
        self._mteb_model_meta = meta.model_copy(update=update, deep=True)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        """Encode with the checkpoint's query or document prompt and return the chosen head."""
        import torch

        dense = self.vector_type == "single_vector"
        encode = _select_encode_function(self.model, prompt_type)

        def encode_batch(
            rows: list[dict[str, Any]], **batch_kwargs: Any
        ) -> Array | list[torch.Tensor]:
            batch_kwargs.pop("output_value", None)
            features = encode(rows, output_value=None, **batch_kwargs)
            if isinstance(features, dict):
                features = [features]
            if dense:
                # numpy, used to join dense batches, has no bfloat16.
                return (
                    torch.stack([item["sentence_embedding"] for item in features])
                    .float()
                    .cpu()
                )
            embeddings = [
                item["token_embeddings"][item["attention_mask"].bool()].cpu()
                for item in features
            ]
            if self.token_pooling is not None:
                embeddings = self.token_pooling.pool(embeddings)
            return embeddings

        is_multimodal = _setup_modality_collator(
            inputs,
            fps=None,
            max_frames=None,
            num_frames=None,
            target_sampling_rate=None,
            max_samples=None,
        )
        return _encode_batches(
            inputs,
            is_multimodal=is_multimodal,
            encode_function=encode_batch,
            prompt=None,
            modalities=self._mteb_model_meta.modalities,
            concatenate_batches=None if dense else _concatenate_ragged_batches,
            # MultiVectorEncoder keeps a call's token embeddings on the device until it
            # returns, so text is encoded one batch at a time.
            encode_text_per_batch=not dense,
            **kwargs,
        )

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Score all pairs with cosine (single vector) or device-blocked MaxSim (multi-vector)."""
        if self.vector_type == "single_vector":
            return super().similarity(embeddings1, embeddings2)
        from sentence_transformers.util import maxsim

        return _multi_vector_similarity(
            embeddings1,
            embeddings2,
            device=self._scoring_device,
            score_function=maxsim,
        )

    def similarity_pairwise(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Score corresponding pairs with cosine or MaxSim."""
        if self.vector_type == "single_vector":
            return super().similarity_pairwise(embeddings1, embeddings2)
        from sentence_transformers.util import maxsim_pairwise

        return maxsim_pairwise(embeddings1, embeddings2, device=self._scoring_device)


granite_embedding_vision_r2 = ModelMeta(
    loader=GraniteEmbeddingVisionR2,
    name="ibm-granite/granite-embedding-748m-vision-r2",
    model_type=["late-interaction"],
    embed_dim=128,
    similarity_fn_name=ScoringFunction.MAX_SIM,
    loader_kwargs=dict(trust_remote_code=True, model_kwargs={"dtype": "bfloat16"}),
    revision="7998c8b63ecc66aa266005eff1bba8b920c1b2d5",
    release_date="2026-11-30",
    languages=GRANITE_VISION_R2_LANGUAGES,
    modalities=["image", "text"],
    n_parameters=748_282_224,
    n_embedding_parameters=201_332_736,
    memory_usage_mb=1427,
    max_tokens=2048,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors"],
    reference="https://huggingface.co/ibm-granite/granite-embedding-748m-vision-r2",
    use_instructions=False,
    training_datasets=GRANITE_VISION_R2_TRAINING_DATA,
    adapted_from="ibm-granite/granite-embedding-311m-multilingual-r2",
    citation=GRANITE_VISION_R2_CITATION,
    contacts=["aashka-trivedi", "pawasthy", "hansolosan"],
    output_dtypes=OutputDType.BF16,
    extra_requirements_groups=["image", "transformers-v5", "sentence-transformers-v6"],
)
