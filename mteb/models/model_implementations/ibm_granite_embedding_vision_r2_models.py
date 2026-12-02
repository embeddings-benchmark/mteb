"""mteb entry for ibm-granite/granite-embedding-748m-vision-r2.

The checkpoint is a sentence-transformers 6 ``MultiVectorEncoder`` with two heads, registered as one
model whose loader takes ``vector_type``:
- ``"multi_vector"`` (default): 128-d token vectors scored with MaxSim, through mteb's
  ``MultiVectorWrapper``. These are the leaderboard results.
- ``"single_vector"``: the 768-d ``[CLS]`` vector scored with cosine similarity, through
  ``GraniteEmbeddingVisionSingleVectorWrapper``. ``SentenceTransformerEncoderWrapper`` cannot be used,
  because ``SentenceTransformer`` silently converts a MultiVectorEncoder checkpoint and drops its
  heads. Run it with ``mteb.get_model(name, vector_type="single_vector")``;
  its results are saved as an experiment of the same model.

Pages reach the model as mteb's RGB PIL images and are passed through without another copy.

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

from mteb.models.model_implementations.ibm_granite_models import (
    GRANITE_R2_LANGUAGES,
    granite_multilingual_r2_training_data,
)
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    MultiVectorWrapper,
    SentenceTransformerEncoderWrapper,
    _resolve_model_prompts,
)
from mteb.types import OutputDType

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from sentence_transformers import MultiVectorEncoder

NAME = "ibm-granite/granite-embedding-748m-vision-r2"
_VECTOR_TYPES = ("multi_vector", "single_vector")
REVISION = "7998c8b63ecc66aa266005eff1bba8b920c1b2d5"

GRANITE_VISION_R2_CITATION = """@misc{granite-embedding-748m-vision-r2,
      title={Granite Embedding Vision R2},
      author={IBM Granite Embedding Team},
      year={2026},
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


class _SentenceEmbeddingView:
    """Exposes a MultiVectorEncoder's pooled CLS head through the SentenceTransformer encode API."""

    def __init__(self, model: MultiVectorEncoder) -> None:
        self._model = model
        self.prompts = getattr(model, "prompts", {})
        self.default_prompt_name = getattr(model, "default_prompt_name", None)

    def __getattr__(self, name: str) -> object:
        return getattr(self._model, name)

    @staticmethod
    def _pooled(
        fn: Callable[..., Any], inputs: list[Any], **kwargs: Any
    ) -> torch.Tensor:
        import torch

        for key in ("output_value", "convert_to_numpy", "convert_to_tensor"):
            kwargs.pop(key, None)
        feats = fn(inputs, output_value=None, **kwargs)
        if isinstance(feats, dict):  # a single input
            feats = [feats]
        return torch.stack([f["sentence_embedding"] for f in feats])

    def encode_query(self, inputs: list[Any], **kwargs: Any) -> torch.Tensor:
        return self._pooled(self._model.encode_query, inputs, **kwargs)

    def encode_document(self, inputs: list[Any], **kwargs: Any) -> torch.Tensor:
        return self._pooled(self._model.encode_document, inputs, **kwargs)

    def encode(self, inputs: list[Any], **kwargs: Any) -> torch.Tensor:
        return self._pooled(self._model.encode, inputs, **kwargs)

    @staticmethod
    def similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        import torch

        a = torch.nn.functional.normalize(torch.as_tensor(a).float(), dim=-1)
        b = torch.nn.functional.normalize(torch.as_tensor(b).float(), dim=-1)
        return a @ b.T


class GraniteEmbeddingVisionSingleVectorWrapper(SentenceTransformerEncoderWrapper):
    """Single-vector (CLS) head of a MultiVectorEncoder checkpoint."""

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        model_prompts: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        from sentence_transformers import MultiVectorEncoder

        mve = MultiVectorEncoder(model, revision=revision, device=device, **kwargs)
        # Not super().__init__: it would either load the path with SentenceTransformer (which
        # drops the heads) or derive a meta from SentenceTransformer-only attributes.
        self.model = _SentenceEmbeddingView(mve)
        self.model_prompts = _resolve_model_prompts(self.model, model_prompts)
        self.fps = self.max_frames = self.num_frames = None
        self.target_sampling_rate = self.max_samples = None
        self.mteb_model_meta = ModelMeta.create_empty(
            overwrites=dict(
                name=model,
                revision=revision,
                loader=type(self),
                similarity_fn_name=ScoringFunction.COSINE,
            )
        )

    @property
    def mteb_model_meta(self) -> ModelMeta | None:
        return self._mteb_model_meta

    @mteb_model_meta.setter
    def mteb_model_meta(self, meta: ModelMeta | None) -> None:
        # The registered meta describes the multi-vector head; this head is a 768-d cosine vector.
        self._mteb_model_meta = (
            None
            if meta is None
            else meta.model_copy(
                update={
                    "embed_dim": 768,
                    "model_type": ["dense"],
                    "similarity_fn_name": ScoringFunction.COSINE,
                },
                deep=True,
            )
        )


class GraniteEmbeddingVisionMultiVectorWrapper(MultiVectorWrapper):
    """Multi-vector (MaxSim) head; the default, so its results stay in the plain revision folder."""

    @property
    def mteb_model_meta(self) -> ModelMeta | None:
        return self._mteb_model_meta

    @mteb_model_meta.setter
    def mteb_model_meta(self, meta: ModelMeta | None) -> None:
        if meta is None:
            self._mteb_model_meta = None
            return
        # mteb saves results under experiments/ when experiment_kwargs is set; dropping the default
        # vector_type keeps multi-vector results where the leaderboard reads them.
        experiment_kwargs = dict(meta.experiment_kwargs or {})
        experiment_kwargs.pop("vector_type", None)
        self._mteb_model_meta = meta.model_copy(
            update={"experiment_kwargs": experiment_kwargs or None}, deep=True
        )


def granite_embedding_vision_loader(
    model_name: str,
    revision: str | None = None,
    vector_type: Literal["multi_vector", "single_vector"] = "multi_vector",
    **kwargs: Any,
) -> (
    GraniteEmbeddingVisionMultiVectorWrapper | GraniteEmbeddingVisionSingleVectorWrapper
):
    """Load one head of the checkpoint: ``"multi_vector"`` (MaxSim) or ``"single_vector"`` (cosine)."""
    if vector_type == "multi_vector":
        return GraniteEmbeddingVisionMultiVectorWrapper(
            model_name, revision=revision, **kwargs
        )
    if vector_type == "single_vector":
        return GraniteEmbeddingVisionSingleVectorWrapper(
            model_name, revision=revision, **kwargs
        )
    raise ValueError(
        f"vector_type must be one of {list(_VECTOR_TYPES)}, got {vector_type!r}"
    )


_COMMON = dict(
    loader_kwargs=dict(trust_remote_code=True, model_kwargs={"dtype": "bfloat16"}),
    revision=REVISION,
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
    extra_requirements_groups=["image"],
)

granite_embedding_vision_r2 = ModelMeta(
    loader=granite_embedding_vision_loader,
    name=NAME,
    model_type=["late-interaction"],
    embed_dim=128,
    similarity_fn_name=ScoringFunction.MAX_SIM,
    **_COMMON,
)
