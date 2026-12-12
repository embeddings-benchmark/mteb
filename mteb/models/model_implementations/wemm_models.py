from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from typing_extensions import override

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    SentenceTransformerEncoderWrapper,
)

if TYPE_CHECKING:
    import numpy as np
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType


class WeMMEncoderWrapper(SentenceTransformerEncoderWrapper):
    """Custom SentenceTransformer encoder wrapper for WeChat WeMM Embedding models."""

    def __init__(self, model: str, revision: str | None = None, **kwargs: Any) -> None:
        super().__init__(model, revision=revision, **kwargs)
        self._restore_tokenizer_normalizer(model, revision)

    def _restore_tokenizer_normalizer(self, model: str, revision: str | None) -> None:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        # transformers>=5.18 rebuilds this tokenizer's normalizer and drops the checkpoint's
        # `\n$` -> "" rule, which shapes the prompt; restore it from tokenizer.json
        tokenizer = self.model[0].processor.tokenizer
        tokenizer_file = hf_hub_download(model, "tokenizer.json", revision=revision)
        tokenizer.backend_tokenizer.normalizer = Tokenizer.from_file(
            tokenizer_file
        ).normalizer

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
        import numpy as np
        from torchvision.transforms.functional import to_pil_image
        from tqdm.auto import tqdm

        features = inputs.dataset.features
        has_video = "video" in features
        is_multimodal = has_video or "image" in features

        if has_video:
            from mteb.models.modality_collators import VideoCollator

            inputs.collate_fn = VideoCollator(
                target_sampling_rate=self.target_sampling_rate or 16000,
                fps=self.fps,
                max_frames=self.max_frames,
                num_frames=self.num_frames,
            )

        instruction = self.get_task_instruction(task_metadata, prompt_type)
        all_embeddings = []

        # Process batches from MTEB's DataLoader
        for batch in tqdm(inputs, desc="Encoding batches"):
            texts = batch.get("text")
            images = batch.get("image")
            videos = batch.get("video")

            if videos is not None:
                videos = [
                    [
                        to_pil_image(
                            f.permute(2, 0, 1)
                            if f.ndim == 3 and f.shape[-1] == 3
                            else f
                        )
                        for f in v.cpu()
                    ]
                    for v in videos
                ]

            batch_size = len(texts or images or videos or [])
            batched_input = []

            for i in range(batch_size):
                text_content = " ".join(
                    [t for t in [instruction, texts[i] if texts else None] if t]
                )

                if is_multimodal:
                    sample = {}
                    if images and images[i] is not None:
                        sample["image"] = images[i]
                    if videos and videos[i] is not None:
                        sample["video"] = videos[i]
                    if text_content:
                        sample["text"] = text_content
                    batched_input.append(sample)
                else:
                    batched_input.append(text_content)

            embeddings = self.model.encode(batched_input, **kwargs)
            all_embeddings.append(embeddings)

        return cast("Array", np.concatenate(all_embeddings, axis=0))


def _wav_bytes(waveform: np.ndarray, sampling_rate: int) -> bytes:
    """A float32 WAV file, which the WeMM-Omni processor decodes like any audio file."""
    import io

    import numpy as np
    from scipy.io import wavfile

    buffer = io.BytesIO()
    wavfile.write(buffer, sampling_rate, np.asarray(waveform, dtype=np.float32))
    return buffer.getvalue()


def _encoded_video(video: object) -> bytes | str:
    """The video's original container (bytes or path), kept by `datasets` on its decoder."""
    encoded = getattr(video, "_hf_encoded", None) or {}
    if encoded.get("bytes"):
        return encoded["bytes"]
    if encoded.get("path") and Path(encoded["path"]).is_file():
        return encoded["path"]
    raise ValueError(
        "WeMM-Embedding-Omni decodes videos itself and needs the original video file, "
        "but the decoder carries no encoded bytes or path."
    )


class _WeMMOmniCollator:
    """Keeps videos as their original container and audio as a 16 kHz WAV.

    The checkpoint's processor samples video frames itself (1 fps, at most 64 frames)
    and, for a video with audio, aligns the soundtrack to the frames on one timeline,
    which needs the source container rather than frames decoded by mteb.
    """

    def __init__(self, max_audio_seconds: float) -> None:
        self.max_audio_seconds = max_audio_seconds

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, list[Any]]:
        from mteb.models.modality_collators import AudioCollator

        sampling_rate = 16000
        batch: dict[str, list[Any]] = {}
        for row in rows:
            for key, raw in row.items():
                value = raw
                if key == "video" and raw is not None:
                    value = _encoded_video(raw)
                elif key == "audio" and raw is not None:
                    value = _wav_bytes(
                        AudioCollator.resample_audio(
                            row,
                            target_sampling_rate=sampling_rate,
                            max_samples=int(self.max_audio_seconds * sampling_rate),
                        ),
                        sampling_rate,
                    )
                batch.setdefault(key, []).append(value)
        return batch


class WeMMOmniEncoderWrapper(WeMMEncoderWrapper):
    """WeMM-Embedding-Omni: `WeMMEncoderWrapper` extended to audio and video with its soundtrack.

    Inputs go through the checkpoint's own processor (via its Sentence Transformers
    module), which takes the instruction as a prefix, decodes media with the authors'
    sampling policy and, for a video together with an audio column, encodes both as one
    joint audio-visual input (the model card's `use_audio_in_video=True` path, with the
    audio column as the aligned soundtrack).
    """

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        *,
        media_batch_size: int = 4,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, revision=revision, **kwargs)
        self.media_batch_size = media_batch_size

    @override
    def _restore_tokenizer_normalizer(self, model: str, revision: str | None) -> None:
        # the Omni processor requires transformers==5.11.0, which keeps the normalizer
        return

    def _truncate(self, text: str) -> str:
        # the processor raises instead of truncating inputs over max_tokens
        processor = self.model[0].processor
        limit = processor.max_tokens - 512
        if len(text) <= limit:
            return text
        tokens = processor.tokenizer.encode(text, add_special_tokens=False)
        return (
            processor.tokenizer.decode(tokens[:limit]) if len(tokens) > limit else text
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
        import numpy as np
        import torch
        from sentence_transformers.util import batch_to_device
        from tqdm.auto import tqdm

        media_keys = [
            key for key in ("image", "video", "audio") if key in inputs.dataset.features
        ]
        if media_keys:
            inputs.collate_fn = _WeMMOmniCollator(
                self.model[0].processor.max_audio_seconds
            )
        chunk_size = self.media_batch_size if media_keys else None
        instruction = self.get_task_instruction(task_metadata, prompt_type) or None

        all_embeddings = []
        for batch in tqdm(inputs, desc="Encoding batches"):
            n_rows = len(
                next(iter(batch[k] for k in ("text", *media_keys) if k in batch))
            )
            samples = []
            for i in range(n_rows):
                sample = {
                    key: batch[key][i]
                    for key in ("image", "video", "audio")
                    if key in batch and batch[key][i] is not None
                }
                text = batch["text"][i] if "text" in batch else None
                if text or not sample:
                    sample["text"] = self._truncate(text or "")
                samples.append(sample)
            for start in range(0, n_rows, chunk_size or n_rows):
                features = self.model[0].preprocess(
                    samples[start : start + (chunk_size or n_rows)],
                    prompt=instruction,
                )
                features = batch_to_device(features, self.model.device)
                with torch.inference_mode():
                    embeddings = self.model(features)["sentence_embedding"]
                all_embeddings.append(embeddings.float().cpu().numpy())

        return cast("Array", np.concatenate(all_embeddings, axis=0))


# --- Private module-level constants ---

_WEMM_CITATION = """@article{zhou_wemm-embedding_2026,
      title={WeMM-Embedding: WeChat Multi-Modal Embedding Technical Report},
      author={Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Fengyun Rao and Jing Lyu},
      year={2026},
      eprint={2608.24053},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.24053},
}"""

_WEMM_LOADER_KWARGS = dict(
    trust_remote_code=True,
    # fps=2: video_processor.fps=2
    # https://huggingface.co/tencent/WeMM-Embedding-2B/blob/main/processor_config.json
    fps=2.0,
    # 64 is an mteb cap; upstream ships max_frames=768
    max_frames=64,
)


wemm_embedding_2b = ModelMeta(
    loader=WeMMEncoderWrapper,
    loader_kwargs=_WEMM_LOADER_KWARGS,
    name="tencent/WeMM-Embedding-2B",
    model_type=["dense"],
    modalities=["text", "image", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    revision="df8094e5caf29083d9cac28e96fad6cfbe3ee57f",
    release_date="2026-08-25",
    n_parameters=2_210_000_000,
    n_embedding_parameters=508_063_744,
    memory_usage_mb=4215,
    max_tokens=262144,
    embed_dim=[64, 128, 256, 512, 1024, 2048],
    license="apache-2.0",
    reference="https://huggingface.co/tencent/WeMM-Embedding-2B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_CITATION,
    public_training_code="https://github.com/Tencent/WeMM-Embedding",
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm"],
)

wemm_embedding_4b = ModelMeta(
    loader=WeMMEncoderWrapper,
    loader_kwargs=_WEMM_LOADER_KWARGS,
    name="tencent/WeMM-Embedding-4B",
    model_type=["dense"],
    modalities=["text", "image", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    revision="a28b25c5d18cf71ec46b115e06ea79ab00ee4819",
    release_date="2026-08-25",
    n_parameters=4_250_000_000,
    n_embedding_parameters=635_079_680,
    memory_usage_mb=8106,
    max_tokens=262144,
    embed_dim=[64, 128, 256, 512, 1024, 2560],
    license="apache-2.0",
    reference="https://huggingface.co/tencent/WeMM-Embedding-4B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_CITATION,
    public_training_code="https://github.com/Tencent/WeMM-Embedding",
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm"],
)

wemm_embedding_9b = ModelMeta(
    loader=WeMMEncoderWrapper,
    loader_kwargs=_WEMM_LOADER_KWARGS,
    name="tencent/WeMM-Embedding-9B",
    model_type=["dense"],
    modalities=["text", "image", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    revision="59f673e3d53c4f71bb364adf344536dc1c2bc95e",
    release_date="2026-08-25",
    n_parameters=9_000_000_000,
    n_embedding_parameters=1_016_127_488,
    memory_usage_mb=17166,
    max_tokens=262144,
    embed_dim=[64, 128, 256, 512, 1024, 2048, 4096],
    license="apache-2.0",
    reference="https://huggingface.co/tencent/WeMM-Embedding-9B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_CITATION,
    public_training_code="https://github.com/Tencent/WeMM-Embedding",
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm"],
)


_WEMM_OMNI_CITATION = """@misc{zhou_wemm-embedding-omni_2026,
      title={WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales},
      author={Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Qijie Wei and Guanyou He and Jinjing Huang and Chen Ling and Rihong Qiu and Feng Lin and Fengyun Rao and Jing Lyu},
      year={2026},
      eprint={2612.15097},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.15097},
}"""

# The checkpoints' remote processor calls require_version("transformers==5.11.0") and
# raises otherwise, so install `transformers==5.11.0` on top of these extras. It is not an
# extra of its own: one more transformers pin in `conflicts` pushes uv.lock past GitHub's
# 100 MiB limit. "av" is the processor's first-choice audio-video decoder.
_WEMM_OMNI_COMMON = dict(
    loader=WeMMOmniEncoderWrapper,
    loader_kwargs=dict(trust_remote_code=True),
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    release_date="2026-12-07",
    # embedding_inference.max_tokens in config.json; the processor rejects longer inputs
    max_tokens=32768,
    license="apache-2.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_OMNI_CITATION,
    # the GitHub repository has inference, serving and evaluation code, not training code
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm", "av"],
)

# Each size is initialised from the WeMM-Video backbone of the same Qwen3.5 size
# (tencent/WeMM-Video-2B, -4B, -9B, -35BA3B; the 0.9B one is not released).
wemm_embedding_omni_0_9b = ModelMeta(
    **_WEMM_OMNI_COMMON,
    name="tencent/WeMM-Embedding-Omni-0.9B",
    revision="aa20360939990e711569a70294d68fe2ddef4094",
    n_parameters=960_585_536,
    n_embedding_parameters=254_031_872,
    memory_usage_mb=1832,
    embed_dim=[64, 128, 256, 512, 1024],
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B",
    adapted_from="Qwen/Qwen3.5-0.8B",
)

wemm_embedding_omni_3b = ModelMeta(
    **_WEMM_OMNI_COMMON,
    name="tencent/WeMM-Embedding-Omni-3B",
    revision="436b9ecf636d7813ec31f216c235c418269eee51",
    n_parameters=3_283_128_136,
    n_embedding_parameters=508_063_744,
    memory_usage_mb=6262,
    embed_dim=[64, 128, 256, 512, 1024, 2048],
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-3B",
    adapted_from="Qwen/Qwen3.5-2B",
)

wemm_embedding_omni_5b = ModelMeta(
    **_WEMM_OMNI_COMMON,
    name="tencent/WeMM-Embedding-Omni-5B",
    revision="2c9dcd54df5ceb9dfa7a078d45a990a6bd95efc4",
    n_parameters=5_611_129_864,
    n_embedding_parameters=635_079_680,
    memory_usage_mb=10702,
    embed_dim=[64, 128, 256, 512, 1024, 2560],
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-5B",
    adapted_from="Qwen/Qwen3.5-4B",
)

wemm_embedding_omni_9b = ModelMeta(
    **_WEMM_OMNI_COMMON,
    name="tencent/WeMM-Embedding-Omni-9B",
    revision="b9a50bdfe95ef1e6cc39d56ab868a476ff1bcbde",
    n_parameters=9_470_492_920,
    n_embedding_parameters=1_016_127_488,
    memory_usage_mb=18064,
    embed_dim=[64, 128, 256, 512, 1024, 2048, 4096],
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-9B",
    adapted_from="Qwen/Qwen3.5-9B",
)

wemm_embedding_omni_35b_a3b = ModelMeta(
    **_WEMM_OMNI_COMMON,
    name="tencent/WeMM-Embedding-Omni-35B-A3B",
    revision="cc7a823eade190c8d8d53ae2d02b4bec5ef3a339",
    n_parameters=35_668_509_048,
    # 8 of 256 experts per token in each of the 40 layers, without the input embeddings
    n_active_parameters_override=3_954_823_544,
    n_embedding_parameters=508_063_744,
    memory_usage_mb=68032,
    embed_dim=[64, 128, 256, 512, 1024, 2048],
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B",
    adapted_from="Qwen/Qwen3.5-35B-A3B",
)
