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
    memory_usage_mb=12,
    max_tokens=None,
    embed_dim=6,
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/persian_text_emotion",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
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
    memory_usage_mb=4,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-nc-sa-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/GreenNode/emotion-vn",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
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
    memory_usage_mb=10,
    max_tokens=None,
    embed_dim=10,
    license="cc-by-sa-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/MattiaSangermano/emit",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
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
    memory_usage_mb=12,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/EmotionAnalysis",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
    reference="https://huggingface.co/saa938/presonance-emotionanalysis-lexical-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"EmotionAnalysisPlus", "EmotionAnalysisPlus.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)

presonance_russian_cedr_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={},
    name="saa938/presonance-russian-cedr-v1",
    revision="f756783cef1026f14e76478cc018c3f0cc72bb2f",
    release_date="2026-12-17",
    languages=["rus-Cyrl"],
    n_parameters=128_348_933,
    n_embedding_parameters=42_303_744,
    memory_usage_mb=490,
    max_tokens=512,
    embed_dim=5,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/CEDRClassification",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
    reference="https://huggingface.co/saa938/presonance-russian-cedr-v1",
    similarity_fn_name="cosine",
    use_instructions=True,
    training_datasets={"CEDRClassification"},
    adapted_from="sergeyzh/BERTA",
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)


class NusaLanguageEncoder(SentenceTransformerEncoderWrapper):
    """Pass the declared subset language to the Sentence Transformers model."""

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
        scripts = task_metadata.hf_subsets_to_langscripts.get(hf_subset, ())
        languages = {script.partition("-")[0] for script in scripts}
        language = next(iter(languages)) if len(languages) == 1 else None
        options = cast("EncodeKwargs", {**kwargs, "language": language})
        return super().encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **options,
        )


presonance_nusa_emotion_v1 = ModelMeta(
    loader=NusaLanguageEncoder,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-nusa-emotion-v1",
    revision="a65da4399b65d47bd6a6a095af5eb4bf99f33bec",
    release_date="2026-12-17",
    languages=[
        "bbc-Latn",
        "bew-Latn",
        "bug-Latn",
        "jav-Latn",
        "mad-Latn",
        "mak-Latn",
        "min-Latn",
        "mui-Latn",
        "rej-Latn",
        "sun-Latn",
    ],
    n_parameters=12322549,
    n_embedding_parameters=0,
    memory_usage_mb=95,
    max_tokens=None,
    embed_dim=7,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/NusaParagraphEmotionClassification",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
    reference="https://huggingface.co/saa938/presonance-nusa-emotion-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"NusaParagraphEmotionClassification"},
    modalities=["text"],
    model_type=["dense"],
)

presonance_amharic_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-amharic-emotion-v1",
    revision="f6079546c4495eed2910c78e88162af57fab4e94",
    release_date="2026-12-17",
    languages=["amh-Ethi"],
    n_parameters=786438,
    n_embedding_parameters=0,
    memory_usage_mb=7,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/EmotionAnalysis",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
    reference="https://huggingface.co/saa938/presonance-amharic-emotion-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"EmotionAnalysisPlus", "EmotionAnalysisPlus.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)


presonance_oromo_emotion_neighbor_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-oromo-emotion-neighbor-v1",
    revision="a292e3f9e139f1f3da733c05308cbdfee26db097",
    release_date="2026-12-17",
    languages=["gaz-Latn"],
    n_parameters=999750,
    n_embedding_parameters=0,
    memory_usage_mb=5,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/EmotionAnalysis",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
    reference="https://huggingface.co/saa938/presonance-oromo-emotion-neighbor-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"EmotionAnalysisPlus", "EmotionAnalysisPlus.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)


presonance_hausa_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-hausa-emotion-v1",
    revision="bbfbd46e9f12b5e69216ba26dd113caa49e06bdc",
    release_date="2026-12-17",
    languages=["hau-Latn"],
    n_parameters=786438,
    n_embedding_parameters=0,
    memory_usage_mb=7,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/EmotionAnalysis",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
    reference="https://huggingface.co/saa938/presonance-hausa-emotion-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"EmotionAnalysisPlus", "EmotionAnalysisPlus.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)


presonance_igbo_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-igbo-emotion-v1",
    revision="c391cfcfd0e4212032c48ca621ca295411f1bfbb",
    release_date="2026-12-17",
    languages=["ibo-Latn"],
    n_parameters=786438,
    n_embedding_parameters=0,
    memory_usage_mb=7,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/EmotionAnalysis",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
    reference="https://huggingface.co/saa938/presonance-igbo-emotion-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"EmotionAnalysisPlus", "EmotionAnalysisPlus.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)


presonance_tigrinya_emotion_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="saa938/presonance-tigrinya-emotion-v1",
    revision="2b6d71bd69ea5ad7d496a2e941fc3b77257cc6a6",
    release_date="2026-12-17",
    languages=["tir-Ethi"],
    n_parameters=786438,
    n_embedding_parameters=0,
    memory_usage_mb=7,
    max_tokens=None,
    embed_dim=6,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/mteb/EmotionAnalysis",
    framework=["Sentence Transformers", "PyTorch"],
    extra_requirements_groups=["sentence-transformers>=6"],
    reference="https://huggingface.co/saa938/presonance-tigrinya-emotion-v1",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"EmotionAnalysisPlus", "EmotionAnalysisPlus.v2"},
    modalities=["text"],
    model_type=["dense"],
    output_dtypes=OutputDType.FLOAT32,
)
