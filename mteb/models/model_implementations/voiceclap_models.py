from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import AudioCollator, seconds_to_samples
from mteb.models.model_meta import ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType
    from mteb.types._encoder_io import AudioInput, TextInput


class VoiceCLAPSmallWrapper(AbsEncoder):
    """Wrapper for the custom-code VoiceCLAP-Small voice-text model.

    The model exposes dedicated ``encode_text`` and ``encode_waveform`` methods
    rather than the SentenceTransformer API, so text and audio are embedded
    separately and fused when both modalities are present.
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        # 30 s: chunk_length=30 (n_ctx=1500 positions); this wrapper serves
        # voiceclap-small, large loads through SentenceTransformerEncoderWrapper
        # https://huggingface.co/VoiceNet/voiceclap-small/blob/main/preprocessor_config.json
        max_audio_length_seconds: float | None = 30.0,
        **kwargs: Any,
    ):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.model = (
            AutoModel.from_pretrained(
                model_name, revision=revision, trust_remote_code=True
            )
            .to(self.device)
            .eval()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
        )
        # 16 kHz: sampling_rate=16000
        # https://huggingface.co/VoiceNet/voiceclap-small/blob/main/preprocessor_config.json
        self.sampling_rate = 16000
        self.max_audio_length_seconds = max_audio_length_seconds

    def get_text_embeddings(
        self,
        inputs: DataLoader[TextInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        text_embeddings = []
        for batch in tqdm(
            inputs, disable=not show_progress_bar, desc="Processing text batches"
        ):
            enc = self.tokenizer(
                batch["text"],
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                features = self.model.encode_text(
                    enc["input_ids"], enc["attention_mask"]
                )
            text_embeddings.append(features.cpu().detach().float().numpy())
        return np.vstack(text_embeddings)

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        import torch

        # the audio encoder needs at least 480 samples (30 ms at 16 kHz)
        inputs.collate_fn = AudioCollator(
            target_sampling_rate=self.sampling_rate,
            max_samples=seconds_to_samples(
                self.max_audio_length_seconds, self.sampling_rate
            ),
            min_samples=480,
        )

        all_features = []
        for batch in tqdm(inputs, disable=not show_progress_bar):
            for audio in batch["audio"]:
                waveform = (
                    torch.from_numpy(np.asarray(audio["array"])).float().to(self.device)
                )
                with torch.no_grad():
                    features = self.model.encode_waveform(waveform)
                all_features.append(features.cpu().detach().float().numpy())
        return np.vstack(all_features)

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
        text_embeddings = None
        audio_embeddings = None

        if "text" in inputs.dataset.features:
            text_embeddings = self.get_text_embeddings(inputs, **kwargs)
        if "audio" in inputs.dataset.features:
            audio_embeddings = self.get_audio_embeddings(inputs, **kwargs)

        if text_embeddings is not None and audio_embeddings is not None:
            if len(text_embeddings) != len(audio_embeddings):
                raise ValueError(
                    "The number of texts and audios must have the same length"
                )
            return text_embeddings + audio_embeddings
        if text_embeddings is not None:
            return text_embeddings
        if audio_embeddings is not None:
            return audio_embeddings
        raise ValueError


# VoiceNet/voiceclap-large can't be loaded (no pooling config, PEFT-wrapped weights);
# laion/voiceclap-large is the authors' fixed copy of the same weights.
voiceclap_large = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="laion/voiceclap-large",
    languages=["eng-Latn"],
    revision="6254dbba9d172288a0d0de1bf453196dedb66483",
    release_date="2026-05-06",
    modalities=["text", "audio"],
    n_parameters=8_931_813_888,
    n_embedding_parameters=544_997_376,
    memory_usage_mb=17036,
    max_tokens=32768,
    embed_dim=3584,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/laion/voiceclap-large",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    adapted_from="LCO-Embedding/LCO-Embedding-Omni-7B",
    superseded_by="laion/voiceclap-large-v2",
    extra_requirements_groups=["multimodal-sbert"],
)

voiceclap_small = ModelMeta(
    loader=VoiceCLAPSmallWrapper,
    name="VoiceNet/voiceclap-small",
    languages=["eng-Latn"],
    revision="5e016951cd69d08daf5550e408a44de57579ede9",
    release_date="2026-05-06",
    modalities=["text", "audio"],
    n_parameters=113_170_898,
    n_embedding_parameters=11_720_448,
    memory_usage_mb=432,
    max_tokens=512,
    embed_dim=768,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch"],
    reference="https://huggingface.co/VoiceNet/voiceclap-small",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    superseded_by="laion/voiceclap-small-v2",
)

# Unlike v1, v2's `encode_waveform` zero-pads <=30 s clips and chunks longer
# clips into non-overlapping 30 s windows, averages, and re-normalises:
# https://huggingface.co/laion/voiceclap-small-v2/blob/0fc94023344829000e4bcb8dadf10825ca995b67/modeling_voiceclap.py#L140-L165
_VOICECLAP_V2_LANGUAGES = [
    "eng-Latn",
    "deu-Latn",
    "fra-Latn",
    "spa-Latn",
    "zho-Hans",
]

voiceclap_small_v2 = ModelMeta(
    loader=VoiceCLAPSmallWrapper,
    loader_kwargs={"max_audio_length_seconds": None},
    name="laion/voiceclap-small-v2",
    languages=_VOICECLAP_V2_LANGUAGES,
    revision="0fc94023344829000e4bcb8dadf10825ca995b67",
    release_date="2026-06-11",
    modalities=["text", "audio"],
    n_parameters=113_170_898,
    n_embedding_parameters=11_720_448,
    memory_usage_mb=432,
    max_tokens=512,
    embed_dim=768,
    license="cc-by-nc-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/laion/voiceclap-small-v2",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets={
        "ExpressoConv",
        "ExpressoRead",
        "VoiceGenderClustering",
        "VoxCelebClustering",
        "VoxCelebSA",
        # Also trained on Emilia, LAION's Got Talent, Majestrino, vocal bursts, EARS
    },
)

voiceclap_commercial = ModelMeta(
    loader=VoiceCLAPSmallWrapper,
    loader_kwargs={"max_audio_length_seconds": None},
    name="laion/voiceclap-commercial",
    languages=_VOICECLAP_V2_LANGUAGES,
    revision="4e0170bf9a7e29704dd3a26ca92855b3cdd8706c",
    release_date="2026-06-15",
    modalities=["text", "audio"],
    n_parameters=113_170_898,
    n_embedding_parameters=11_720_448,
    memory_usage_mb=432,
    max_tokens=512,
    embed_dim=768,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/laion/voiceclap-commercial",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=set(
        # Emilia-YODAS (CC BY 4.0 subset), LAION's Got Talent, Majestrino
    ),
)
