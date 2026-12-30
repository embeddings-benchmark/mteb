from __future__ import annotations

import logging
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
    from mteb.types._encoder_io import AudioInput


logger = logging.getLogger(__name__)


class EncodecWrapper(AbsEncoder):
    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        # no limit: chunk_length_s=null
        # https://huggingface.co/facebook/encodec_24khz/blob/main/config.json
        max_audio_length_seconds: float | None = None,
        **kwargs: Any,
    ):
        import torch
        from transformers import AutoProcessor, EncodecModel

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device = device
        self.max_audio_length_seconds = max_audio_length_seconds

        self.model = EncodecModel.from_pretrained(model_name, revision=revision).to(
            device
        )
        self.model.eval()

        self.processor = AutoProcessor.from_pretrained(model_name, revision=revision)
        self.sampling_rate = self.processor.sampling_rate  # from checkpoint (24 kHz)
        self.hop_length = int(np.prod(self.model.config.upsampling_ratios))  # 320

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        max_samples = seconds_to_samples(
            self.max_audio_length_seconds, self.sampling_rate
        )
        inputs.collate_fn = AudioCollator(
            target_sampling_rate=self.sampling_rate, max_samples=max_samples
        )

        all_embeddings = []

        for batch in tqdm(
            inputs,
            disable=not show_progress_bar,
        ):
            audio_array = [audio["array"] for audio in batch["audio"]]
            audio_arrays = []
            for array in audio_array:
                # pad only to one latent frame: the encoder takes any length.
                # AudioCollator yields numpy
                min_samples = self.hop_length
                array = np.asarray(array)  # noqa: PLW2901
                if array.shape[-1] < min_samples:
                    array = np.pad(  # noqa: PLW2901
                        array, (0, min_samples - array.shape[-1])
                    )

                audio_arrays.append(array)

            with torch.no_grad():
                # one clip per forward: batch padding would enter the time mean
                for array in audio_arrays:
                    processed = self.processor(
                        raw_audio=[array],
                        sampling_rate=self.sampling_rate,
                        return_tensors="pt",
                    )
                    input_values = processed["input_values"].to(self.device)

                    # Add channel dimension if needed (B, T) -> (B, 1, T)
                    if input_values.dim() == 2:
                        input_values = input_values.unsqueeze(1)

                    # Get the latent representations directly from the encoder;
                    # cuDNN rejects the encoder's input past ~850 s of audio
                    # (CUDNN_STATUS_NOT_SUPPORTED), the native kernels do not
                    with torch.backends.cudnn.flags(enabled=False):
                        latent = self.model.encoder(input_values)

                    # Validate latent has time frames
                    if latent.shape[2] == 0:
                        raise ValueError(
                            f"Encodec encoder produced 0 time frames. "
                            f"Input shape: {input_values.shape}, latent shape: {latent.shape}"
                        )

                    # Apply mean pooling over the time dimension to get fixed-size embeddings
                    embeddings = torch.mean(
                        latent, dim=2
                    )  # Average over time dimension

                    # Normalize embeddings
                    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)  # noqa: PLR6104

                    all_embeddings.append(embeddings.cpu().detach())

        return torch.cat(all_embeddings, dim=0).numpy()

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
        if "audio" not in inputs.dataset.features:
            raise ValueError("EncodecWrapper only supports audio inputs.")
        return self.get_audio_embeddings(inputs, **kwargs)


encodec_24khz = ModelMeta(
    loader=EncodecWrapper,
    name="facebook/encodec_24khz",
    languages=["eng-Latn"],
    open_weights=True,
    revision="c1dbe2ae3f1de713481a3b3e7c47f357092ee040",
    release_date="2022-10-25",
    max_tokens=None,
    n_parameters=23_273_218,
    n_embedding_parameters=0,
    memory_usage_mb=88,
    embed_dim=128,
    license="cc-by-nc-4.0",
    reference="https://huggingface.co/facebook/encodec_24khz",
    similarity_fn_name="cosine",
    framework=["PyTorch"],
    use_instructions=False,
    public_training_code="https://github.com/facebookresearch/encodec",
    public_training_data=None,
    training_datasets={
        "FSD50K",
        "CommonVoiceMini17A2TRetrieval",
        "AudioSetMini",
        # DNS Challenge 4, Jamendo (not in MTEB)
    },
    modalities=["audio"],
    citation="""
@article{efossez_high_2023,
  archiveprefix = {arXiv},
  author = {Alexandre D{\\'e}fossez and Jade Copet and Gabriel Synnaeve and Yossi Adi},
  eprint = {2210.13438},
  issn = {2835-8856},
  journal = {Transactions on Machine Learning Research},
  note = {Featured Certification, Reproducibility Certification},
  title = {High Fidelity Neural Audio Compression},
  url = {https://openreview.net/forum?id=ivCd8z8zR2},
  year = {2023},
}""",
)
