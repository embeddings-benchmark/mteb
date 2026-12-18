from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import AudioCollator, seconds_to_samples

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType
    from mteb.types._encoder_io import AudioInput, TextInput


class Wav2ClipZeroShotWrapper(AbsEncoder):
    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        # uncapped: Wav2CLIP declares no input length. Set this to truncate; it
        # was previously declared but never applied.
        max_audio_length_seconds: float | None = None,
        **kwargs: Any,
    ):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        from wav2clip import embed_audio, get_model

        self.embed_audio = embed_audio
        # audio side
        self.device = device
        self.audio_model = get_model().to(device)
        self.sampling_rate = 16_000
        self.max_audio_length_seconds = max_audio_length_seconds

        # text side (CLIP) - we use the standard OpenAI CLIP model as mentioned in paper
        # Wav2Clip aligns audio embeddings to CLIP's embedding space using this specific model
        clip_model_name = "openai/clip-vit-base-patch32"
        clip_revision = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
        self.clip = CLIPModel.from_pretrained(
            clip_model_name, revision=clip_revision, device_map=device
        )
        self.clip.eval()
        self.clip_processor = CLIPProcessor.from_pretrained(
            clip_model_name, revision=clip_revision
        )

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:

        inputs.collate_fn = AudioCollator(target_sampling_rate=self.sampling_rate)

        all_embeddings = []

        # Process each DataLoader batch separately
        for batch in tqdm(
            inputs, desc="Processing audio batches", disable=not show_progress_bar
        ):
            audio_arrays = [audio["array"] for audio in batch["audio"]]
            cap = seconds_to_samples(self.max_audio_length_seconds, self.sampling_rate)
            if cap is not None:
                audio_arrays = [w[..., :cap] for w in audio_arrays]

            # one clip per call: padding and wav2clip's batch-wide input
            # normalisation would make embeddings depend on batch-mates
            batch_embeds = np.concatenate(
                [
                    self.embed_audio(
                        np.asarray(wav, dtype=np.float32)[None], self.audio_model
                    )
                    for wav in audio_arrays
                ]
            )

            # Normalize each embedding in the batch
            norms = np.linalg.norm(batch_embeds, axis=-1, keepdims=True)
            normalized_embeds = batch_embeds / norms

            # Add each embedding from the batch
            for embed in normalized_embeds:
                all_embeddings.append(embed.reshape(1, -1))

        return np.vstack(all_embeddings)

    def get_text_embeddings(
        self,
        inputs: DataLoader[TextInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        text_embeddings = []
        for batch in tqdm(
            inputs, disable=not show_progress_bar, desc="Processing text batches"
        ):
            texts = batch["text"]
            features = self.clip_processor(
                text=texts, return_tensors="pt", padding=True, truncation=True
            )
            features = {k: v.to(self.device) for k, v in features.items()}

            with torch.no_grad():
                text_features = self.clip.get_text_features(**features)
                if isinstance(text_features, BaseModelOutputWithPooling):
                    text_features = text_features.pooler_output
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)  # noqa: PLR6104
            text_embeddings.append(text_features.cpu().detach().numpy())

        return np.vstack(text_embeddings)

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
                    "The number of texts and images must have the same length"
                )
            fused_embeddings = text_embeddings + audio_embeddings
            return fused_embeddings
        if text_embeddings is not None:
            return text_embeddings
        if audio_embeddings is not None:
            return audio_embeddings
        raise ValueError


wav2clip_zero = ModelMeta(
    loader=Wav2ClipZeroShotWrapper,
    name="lyrebird/wav2clip",
    languages=["eng-Latn"],
    revision="no_revision",
    release_date="2022-03-15",
    modalities=["audio", "text"],
    n_parameters=163_000_000,  # wav2clip: 11.7M + CLIP: 151.3M ≈ 163M
    memory_usage_mb=622,  # wav2clip: 44.65MB + CLIP: 577.08MB ≈ 622MB
    max_tokens=None,
    embed_dim=512,
    license="mit",
    open_weights=True,
    framework=["PyTorch"],
    reference="https://github.com/descriptinc/lyrebird-wav2clip",
    similarity_fn_name="cosine",
    use_instructions=False,
    public_training_code="https://github.com/descriptinc/lyrebird-wav2clip",
    public_training_data="https://github.com/descriptinc/lyrebird-wav2clip#data",
    training_datasets=set(
        # VGGSound (not in MTEB)
    ),
    citation="""
@inproceedings{wu_wav2clip_2022,
  author = {Wu, Ho-Hsiang and Seetharaman, Prem and Kumar, Kundan and Bello, Juan Pablo},
  booktitle = {ICASSP 2022 - 2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  doi = {10.1109/icassp43922.2022.9747669},
  month = {May},
  pages = {4563–4567},
  publisher = {IEEE},
  title = {Wav2CLIP: Learning Robust Audio Representations from Clip},
  url = {https://doi.org/10.1109/icassp43922.2022.9747669},
  year = {2022},
}""",
    extra_requirements_groups=["wav2clip==0.1.0", "accelerate>=0.26.0"],
)
