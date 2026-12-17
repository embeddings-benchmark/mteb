from __future__ import annotations

from typing import TYPE_CHECKING, cast

from mteb.models import ModelMeta, SentenceTransformerEncoderWrapper

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs, PromptType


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
    reference="https://huggingface.co/saa938/presonance-nusa-emotion-v1",
    similarity_fn_name="dot",
    use_instructions=False,
    training_datasets={"NusaParagraphEmotionClassification"},
    modalities=["text"],
    model_type=["dense"],
)
