"""Presonance text emotion readers."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from mteb.models import ModelMeta, SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType


class LanguageAwareEncoder(SentenceTransformerEncoderWrapper):
    """Select the released language head using task subset metadata."""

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
        """Encode texts with the language head for this subset, when available."""
        scripts = task_metadata.hf_subsets_to_langscripts.get(hf_subset, ())
        locales = {script.split("-", 1)[0] for script in scripts}
        language = next(iter(locales)) if len(locales) == 1 else None
        if language not in {"xho", "pcm"}:
            language = None
        options = cast("EncodeKwargs", {**kwargs, "language": language})
        return super().encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **options,
        )


presonance_persian_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-persian-emotion-v1",
    revision="261f82bd17d07b7f49f0af07b3693f5c0e6e35c2",
    release_date="2026-12-16",
    languages=["fas-Arab"],
    n_parameters=1_598_330,
    n_embedding_parameters=0,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=6,
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/persian_text_emotion",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-persian-emotion-v1",
    similarity_fn_name="dot",
    use_instructions=False,
    training_datasets={"PersianTextEmotion", "PersianTextEmotion.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)

presonance_vietnamese_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-vietnamese-emotion-v1",
    revision="e778d320a76beb4c1fc23ae092db4c189697543d",
    release_date="2026-12-16",
    languages=["vie-Latn"],
    n_parameters=570_738,
    n_embedding_parameters=0,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-nc-sa-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/GreenNode/emotion-vn",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-vietnamese-emotion-v1",
    similarity_fn_name="dot",
    use_instructions=False,
    training_datasets={"EmotionVNClassification"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)

presonance_italian_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-italian-emotion-v1",
    revision="c3467a0dd64b110432bf1161226fe9915caf0da1",
    release_date="2026-12-16",
    languages=["ita-Latn"],
    n_parameters=1_344_892,
    n_embedding_parameters=0,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=10,
    license="cc-by-sa-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/MattiaSangermano/emit",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-italian-emotion-v1",
    similarity_fn_name="dot",
    use_instructions=False,
    training_datasets={"EmitClassification"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)

presonance_emotionanalysis_lexical_v1 = ModelMeta(
    loader=LanguageAwareEncoder,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-emotionanalysis-lexical-v1",
    revision="1301a21c6b37517f5fd589e387269894ec9e49b6",
    release_date="2026-12-16",
    languages=["pcm-Latn", "xho-Latn"],
    n_parameters=1572876,
    n_embedding_parameters=0,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/EmotionAnalysis",
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/saa938/presonance-emotionanalysis-lexical-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"EmotionAnalysisPlus", "EmotionAnalysisPlus.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)
