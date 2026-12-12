from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

from mteb._log_once import LogOnce
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    SentenceTransformerEncoderWrapper,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

logger = logging.getLogger(__name__)
log_once = LogOnce(logger)


class WeMMEncoderWrapper(SentenceTransformerEncoderWrapper):
    """Custom SentenceTransformer encoder wrapper for WeChat WeMM Embedding models."""

    def __init__(self, model: str, revision: str | None = None, **kwargs: Any) -> None:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        super().__init__(model, revision=revision, **kwargs)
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


def _wemm_omni_video_collator(
    *, target_sampling_rate: int, fps: float, max_frames: int
) -> Callable[[list[dict[str, Any]]], BatchedInput]:
    """Sample video frames the way the checkpoint's `media_loader._decode_video_torchcodec` does.

    One frame per `1 / fps` seconds from the first frame, or `max_frames` evenly spaced frames when that is more.
    https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B/blob/aa20360939990e711569a70294d68fe2ddef4094/media_loader.py#L232
    """
    from mteb.models.modality_collators import AudioCollator
    from mteb.types._encoder_io import AudioInputItem

    def collate(inputs: list[dict[str, Any]]) -> BatchedInput:
        for row in inputs:
            video = row.get("video")
            if video is not None:
                total = video.metadata.num_frames
                source_fps = video.metadata.average_fps
                indices = list(range(0, total, max(1, round(source_fps / fps))))
                if len(indices) > max_frames:
                    indices = [
                        round(i * (total - 1) / (max_frames - 1))
                        for i in range(max_frames)
                    ]
                row["video"] = video.get_frames_at(indices).data
                row["video_metadata"] = {
                    "fps": source_fps,
                    "total_num_frames": total,
                    "duration": video.metadata.end_stream_seconds,
                    "frames_indices": indices,
                }
            if row.get("audio") is not None:
                row["audio"] = AudioInputItem(
                    array=AudioCollator.resample_audio(
                        row, target_sampling_rate=target_sampling_rate
                    ),
                    sampling_rate=target_sampling_rate,
                )
        return cast(
            "BatchedInput", {key: [row.get(key) for row in inputs] for key in inputs[0]}
        )

    return collate


class WeMMOmniEncoderWrapper(SentenceTransformerEncoderWrapper):
    """SentenceTransformer encoder wrapper for WeChat WeMM-Embedding-Omni models.

    The checkpoint's processor takes the instruction as a separate `instruction` field, audio as a
    `(waveform, sampling_rate)` tuple, and video as frames with their timestamps.
    """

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

        from mteb.models.sentence_transformer_wrapper import _setup_modality_collator
        from mteb.types import PromptType

        if "video" in inputs.dataset.features:
            inputs.collate_fn = _wemm_omni_video_collator(
                target_sampling_rate=self.target_sampling_rate or 16000,
                fps=self.fps,
                max_frames=self.max_frames,
            )
        else:
            _setup_modality_collator(
                inputs,
                fps=self.fps,
                max_frames=self.max_frames,
                num_frames=self.num_frames,
                target_sampling_rate=self.target_sampling_rate,
                max_samples=self.max_samples,
            )
        maeb_instructions = _WEMM_OMNI_MAEB_INSTRUCTIONS.get(task_metadata.name)
        # elsewhere the authors' evaluation code instructs queries only
        # https://github.com/Tencent/WeMM-Embedding/tree/main/mmeb_v3_eval
        default_instruction = (
            None
            if prompt_type == PromptType.document
            else self.get_task_instruction(task_metadata, prompt_type)
        )
        tokenizer = self.model[0].tokenizer
        # the processor raises instead of truncating past max_tokens; leave room for the instruction and template
        max_text_tokens = int(cast("float", self.mteb_model_meta.max_tokens)) - 1024

        batch_kwargs = {**kwargs, "show_progress_bar": False}
        all_embeddings = []
        for batch in tqdm(
            inputs,
            desc="Encoding batches",
            disable=not kwargs.get("show_progress_bar", True),
        ):
            batch_size = len(next(iter(batch.values())))
            rows = []
            for i in range(batch_size):
                row: dict[str, Any] = {}
                if batch.get("text") and batch["text"][i] is not None:
                    text = batch["text"][i]
                    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                    if len(token_ids) > max_text_tokens:
                        text = tokenizer.decode(token_ids[:max_text_tokens])
                    row["text"] = text
                if batch.get("image") and batch["image"][i] is not None:
                    row["image"] = batch["image"][i]
                if batch.get("video") and batch["video"][i] is not None:
                    metadata = batch["video_metadata"][i]
                    row["video"] = {
                        "frames": [
                            to_pil_image(
                                f.permute(2, 0, 1)
                                if f.ndim == 3 and f.shape[-1] == 3
                                else f
                            )
                            for f in batch["video"][i].cpu()
                        ],
                        # the checkpoint's timestamp policy: source frame index / source fps
                        "frame_timestamps": [
                            index / metadata["fps"]
                            for index in metadata["frames_indices"]
                        ],
                        "sample_fps": self.fps,
                    }
                    if batch.get("audio") and batch["audio"][i] is not None:
                        # joint audio-video needs the original container file, which mteb does not keep
                        log_once.warning(
                            "WeMM-Embedding-Omni encodes video frames without their audio track."
                        )
                elif batch.get("audio") and batch["audio"][i] is not None:
                    audio = batch["audio"][i]
                    row["audio"] = (audio["array"], audio["sampling_rate"])
                instruction = default_instruction
                if maeb_instructions is not None:
                    side = (
                        prompt_type.value
                        if prompt_type is not None
                        and prompt_type.value in maeb_instructions
                        else ("audio" if "audio" in row else "text")
                    )
                    instruction = maeb_instructions[side]
                if instruction and "audio" in row and "text" not in row:
                    # the authors put the instruction after the audio
                    # https://github.com/Tencent/WeMM-Embedding/issues/19
                    row["text"] = instruction
                elif instruction:
                    row["instruction"] = instruction
                rows.append(row)
            all_embeddings.append(self.model.encode(rows, **batch_kwargs))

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

_WEMM_OMNI_CITATION = """@techreport{zhou_wemm-embedding-omni_2026,
      title={WeMM-Embedding-Omni: Pushing the Embedding Frontier Across Modalities, Tasks, and Scales},
      author={Junjie Zhou and Ke Mei and Lei Li and Tianyi Wang and Qijie Wei and Guanyou He and Jinjing Huang and Chen Ling and Rihong Qiu and Feng Lin and Fengyun Rao and Jing Lyu},
      institution={WeChat Vision, Tencent},
      year={2026},
      eprint={2612.15097},
      archivePrefix={arXiv},
      url={https://arxiv.org/abs/2612.15097},
}"""

# The authors' MAEB instructions, by task and side; retrieval and reranking instruct both queries and documents
# https://github.com/Tencent/WeMM-Embedding/issues/19
_WEMM_OMNI_MAEB_INSTRUCTIONS: dict[str, dict[str, str]] = {
    "ClothoT2ARetrieval": {
        "query": "Retrieve audio recordings whose sounds match this description.",
        "document": "Represent the audible sound events and acoustic scene in this audio.",
    },
    "MACST2ARetrieval": {
        "query": "Retrieve audio recordings whose sounds match this description.",
        "document": "Represent the audible sound events and acoustic scene in this audio.",
    },
    "UrbanSound8KT2ARetrieval": {
        "query": "Retrieve audio recordings whose sounds match this description.",
        "document": "Represent the audible sound events and acoustic scene in this audio.",
    },
    "CommonVoiceMini21T2ARetrieval": {
        "query": "Retrieve speech recordings that match the words in this transcription.",
        "document": "Represent the words spoken in this audio.",
    },
    "FleursT2ARetrieval": {
        "query": "Retrieve speech recordings that match the words in this transcription.",
        "document": "Represent the words spoken in this audio.",
    },
    "GigaSpeechT2ARetrieval": {
        "query": "Retrieve speech recordings that match the words in this transcription.",
        "document": "Represent the words spoken in this audio.",
    },
    "SpokenSQuADT2ARetrieval": {
        "query": "Retrieve spoken passages that answer this question.",
        "document": "Represent the meaning of this spoken passage for answering questions.",
    },
    "JamAltArtistA2ARetrieval": {
        "query": "Retrieve songs performed by the same artist as this audio clip.",
        "document": "Represent the performing artist characteristics of this song audio.",
    },
    "JamAltLyricA2TRetrieval": {
        "query": "Retrieve the lyrics sung in this song audio.",
        "document": "Represent the words of these song lyrics.",
    },
    "GTZANAudioReranking": {
        "query": "Retrieve music clips with the same musical genre as this audio.",
        "document": "Represent the musical genre of this audio.",
    },
    "BeijingOpera": {
        "audio": "Represent the percussion instrument sounds in this Beijing opera audio.",
    },
    "BirdCLEF": {
        "audio": "Represent the species-specific animal vocalizations in this audio.",
    },
    "CREMA_D": {
        "audio": "Represent the emotion expressed by the speaker in this audio.",
    },
    "CommonLanguageAgeDetection": {
        "audio": "Represent the speaker's age-related vocal characteristics in this audio.",
    },
    "GTZANGenre": {
        "audio": "Represent the musical genre of this audio.",
    },
    "IEMOCAPGender": {
        "audio": "Represent the speaker's gender-related vocal characteristics in this audio.",
    },
    "MInDS14": {
        "audio": "Represent the intent expressed in this spoken request.",
    },
    "MridinghamTonic": {
        "audio": "Represent the tonic pitch of the mridangam percussion in this audio.",
    },
    "SIBFLEURS": {
        "audio": "Represent the topic discussed in this speech.",
    },
    "VoxCelebSA": {
        "audio": "Represent the sentiment expressed in this speech.",
    },
    "VoxPopuliLanguageID": {
        "audio": "Represent the language spoken in this audio.",
    },
    "CREMA_DClustering": {
        "audio": "Represent the emotion expressed by the speaker in this audio.",
    },
    "VehicleSoundClustering": {
        "audio": "Represent the type of vehicle producing the sounds in this audio.",
    },
    "VoxPopuliGenderClustering": {
        "audio": "Represent the speaker's gender-related vocal characteristics in this audio.",
    },
    "CREMADPairClassification": {
        "audio": "Represent the emotion expressed by the speaker to compare emotions across speech recordings.",
    },
    "NMSQAPairClassification": {
        "audio": "Represent the meaning of this speech to assess whether a spoken answer is relevant to a spoken question.",
    },
    "VoxPopuliAccentPairClassification": {
        "audio": "Represent the speaker's regional English accent to compare accents across speech recordings.",
    },
    "RavdessZeroshot": {
        "audio": "Represent the vocal emotion in this speech to match an emotion description.",
        "text": "Represent the vocal emotion described by this text.",
    },
    "SpeechCommandsZeroshotv0.02": {
        "audio": "Represent the spoken command or background sound in this audio to match a category description.",
        "text": "Represent the spoken command or background sound category described by this text.",
    },
    "FSD2019Kaggle": {
        "audio": "Represent all audible sound events in this audio.",
    },
}

_WEMM_OMNI_LOADER_KWARGS = dict(
    trust_remote_code=True,
    # the checkpoint samples video at 1 fps, up to 64 frames
    # https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B/blob/aa20360939990e711569a70294d68fe2ddef4094/config.json
    fps=1.0,
    max_frames=64,
)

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

wemm_embedding_omni_0_9b = ModelMeta(
    loader=WeMMOmniEncoderWrapper,
    loader_kwargs=_WEMM_OMNI_LOADER_KWARGS,
    name="tencent/WeMM-Embedding-Omni-0.9B",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    revision="aa20360939990e711569a70294d68fe2ddef4094",
    release_date="2026-12-07",
    n_parameters=960_586_049,
    n_embedding_parameters=254_031_872,
    memory_usage_mb=1832,
    max_tokens=32768,
    embed_dim=[64, 128, 256, 512, 1024],
    license="apache-2.0",
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-0.9B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_OMNI_CITATION,
    public_training_code="https://github.com/Tencent/WeMM-Embedding",
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm"],
)

wemm_embedding_omni_3b = ModelMeta(
    loader=WeMMOmniEncoderWrapper,
    loader_kwargs=_WEMM_OMNI_LOADER_KWARGS,
    name="tencent/WeMM-Embedding-Omni-3B",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    revision="436b9ecf636d7813ec31f216c235c418269eee51",
    release_date="2026-12-07",
    n_parameters=3_283_128_649,
    n_embedding_parameters=508_063_744,
    memory_usage_mb=6262,
    max_tokens=32768,
    embed_dim=[64, 128, 256, 512, 1024, 2048],
    license="apache-2.0",
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-3B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_OMNI_CITATION,
    public_training_code="https://github.com/Tencent/WeMM-Embedding",
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm"],
)

wemm_embedding_omni_5b = ModelMeta(
    loader=WeMMOmniEncoderWrapper,
    loader_kwargs=_WEMM_OMNI_LOADER_KWARGS,
    name="tencent/WeMM-Embedding-Omni-5B",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    revision="2c9dcd54df5ceb9dfa7a078d45a990a6bd95efc4",
    release_date="2026-12-07",
    n_parameters=5_611_130_377,
    n_embedding_parameters=635_079_680,
    memory_usage_mb=10702,
    max_tokens=32768,
    embed_dim=[64, 128, 256, 512, 1024, 2560],
    license="apache-2.0",
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-5B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_OMNI_CITATION,
    public_training_code="https://github.com/Tencent/WeMM-Embedding",
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm"],
)

wemm_embedding_omni_9b = ModelMeta(
    loader=WeMMOmniEncoderWrapper,
    loader_kwargs=_WEMM_OMNI_LOADER_KWARGS,
    name="tencent/WeMM-Embedding-Omni-9B",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    revision="b9a50bdfe95ef1e6cc39d56ab868a476ff1bcbde",
    release_date="2026-12-07",
    n_parameters=9_470_493_433,
    n_embedding_parameters=1_016_127_488,
    memory_usage_mb=18064,
    max_tokens=32768,
    embed_dim=[64, 128, 256, 512, 1024, 2048, 4096],
    license="apache-2.0",
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-9B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_OMNI_CITATION,
    public_training_code="https://github.com/Tencent/WeMM-Embedding",
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm"],
)

wemm_embedding_omni_35b_a3b = ModelMeta(
    loader=WeMMOmniEncoderWrapper,
    loader_kwargs=_WEMM_OMNI_LOADER_KWARGS,
    name="tencent/WeMM-Embedding-Omni-35B-A3B",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=["zho-Hans", "eng-Latn"],
    open_weights=True,
    revision="cc7a823eade190c8d8d53ae2d02b4bec5ef3a339",
    release_date="2026-12-07",
    n_parameters=35_668_509_560,
    n_embedding_parameters=508_063_744,
    # 8 of 256 routed experts per token in each of the 40 layers
    n_active_parameters_override=3_954_824_056,
    memory_usage_mb=68032,
    max_tokens=32768,
    embed_dim=[64, 128, 256, 512, 1024, 2048],
    license="apache-2.0",
    reference="https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    citation=_WEMM_OMNI_CITATION,
    public_training_code="https://github.com/Tencent/WeMM-Embedding",
    public_training_data=None,
    training_datasets=None,
    extra_requirements_groups=["wemm"],
)
