from __future__ import annotations

import contextlib
import logging
import tempfile
from pathlib import Path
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

logger = logging.getLogger(__name__)


class MSClapWrapper(AbsEncoder):
    def __init__(
        self,
        model_name: str = "microsoft/msclap-2023",
        revision: str | None = None,
        device: str | None = None,
        # None: msclap's own duration; longer input hits its random-window branch
        # https://github.com/microsoft/CLAP/blob/main/msclap/configs/config_2023.yml
        max_audio_length_seconds: float | None = None,
        **kwargs: Any,
    ):
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        from huggingface_hub import hf_hub_download
        from msclap import CLAP

        self.model_name = model_name
        self.device = device

        self.version = "2022" if "2022" in self.model_name else "2023"

        self.use_cuda = device == "cuda"
        # msclap downloads its weights from microsoft/msclap at main; fetch them
        # at the pinned revision instead.
        model_fp = hf_hub_download(
            CLAP.model_repo, CLAP.model_name[self.version], revision=revision
        )
        self.model = CLAP(
            model_fp=model_fp, version=self.version, use_cuda=self.use_cuda
        )
        self.model.clap = self.model.clap.to(self.device)
        self.tokenizer = self.model.tokenizer
        # 44100 for 2022 and 2023: msclap's own config
        # https://github.com/microsoft/CLAP/blob/main/msclap/configs/config_2023.yml
        self.sampling_rate = int(self.model.args.sampling_rate)
        self.max_audio_length_seconds = (
            float(self.model.args.duration)
            if max_audio_length_seconds is None
            else max_audio_length_seconds
        )

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        import soundfile as sf
        import torch

        inputs.collate_fn = AudioCollator(
            target_sampling_rate=self.sampling_rate,
            max_samples=seconds_to_samples(
                self.max_audio_length_seconds, self.sampling_rate
            ),
        )

        all_embeddings = []
        for batch in tqdm(
            inputs,
            disable=not show_progress_bar,
        ):
            temp_files = []
            audio_arrays = [audio["array"] for audio in batch["audio"]]

            try:
                for array in audio_arrays:
                    # Write to temp file - msclap expects file paths
                    with tempfile.NamedTemporaryFile(
                        suffix=".wav", delete=False
                    ) as temp_file:
                        temp_files.append(temp_file.name)
                    # write after closing the handle so soundfile owns the file;
                    # float, because resampled audio is off the 16-bit grid and
                    # 2023 is sensitive to that quantisation
                    sf.write(temp_file.name, array, self.sampling_rate, subtype="FLOAT")

                with torch.no_grad():
                    # Use the official msclap API that expects file paths
                    # https://github.com/microsoft/CLAP#api
                    audio_features = self.model.get_audio_embeddings(
                        temp_files, resample=False
                    )
                    # Normalize embeddings
                    audio_features = audio_features / audio_features.norm(  # noqa: PLR6104
                        dim=-1, keepdim=True
                    )
                    all_embeddings.append(audio_features.cpu().detach().numpy())
            finally:
                # Clean up temp files

                for f in temp_files:
                    with contextlib.suppress(OSError):
                        Path(f).unlink()

        return np.vstack(all_embeddings)

    def get_text_embeddings(
        self,
        inputs: DataLoader[TextInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        import torch

        text_embeddings = []
        for batch in tqdm(
            inputs, disable=not show_progress_bar, desc="Processing text batches"
        ):
            texts = batch["text"]
            # msclap appends this for the GPT-2 text encoder (2023), which pools
            # on it; BERT (2022) gets no suffix
            # https://github.com/microsoft/CLAP/blob/main/msclap/CLAPWrapper.py
            if "gpt" in self.model.args.text_model:
                texts = [text + " <|endoftext|>" for text in texts]

            # msclap pads to text_len but does not truncate, so long captions keep
            # their end-of-text token; cut only at the encoder's position limit.
            # Padding length does not matter: pads are id 0 and the GPT-2 encoder
            # pools at the last non-zero id (BERT, 2022, uses CLS).
            features = self.tokenizer(
                texts,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
            )
            features = {k: v.to(self.device) for k, v in features.items()}

            with torch.no_grad():
                text_features = self.model.clap.caption_encoder(features)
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


# Microsoft CLAP Model metadata
ms_clap_2022 = ModelMeta(
    loader=MSClapWrapper,
    name="microsoft/msclap-2022",
    languages=["eng-Latn"],
    revision="c47d441165daa21986ead0850660917636a81775",  # microsoft/msclap
    release_date="2022-12-01",
    modalities=["audio", "text"],
    n_parameters=196_000_000,
    memory_usage_mb=750,
    max_tokens=None,
    embed_dim=1024,
    license="mit",
    open_weights=True,
    public_training_code="https://github.com/microsoft/CLAP",
    public_training_data="https://github.com/microsoft/CLAP",
    framework=["PyTorch"],
    reference="https://github.com/microsoft/CLAP",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={
        "ESC50",
        "FSD50K",
        "AudioCapsA2TRetrieval",
        "AudioSetMini",
        "GTZANGenre",
        "UrbanSound8k",
        "ClothoA2TRetrieval",
        # FreeMusic (not in MTEB)
    },
    citation="""
@inproceedings{elizalde_clap_2023,
  title={Clap learning audio concepts from natural language supervision},
  author={Elizalde, Benjamin and Deshmukh, Soham and Al Ismail, Mahmoud and Wang, Huaming},
  booktitle={ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={1--5},
  year={2023},
  organization={IEEE}
}
""",
    # msclap needs pandas<3, which has no Python 3.15 wheels
    extra_requirements_groups=[
        "msclap>=1.3.4; python_version < '3.15'",
        "soundfile>=0.13.1",
    ],
)

ms_clap_2023 = ModelMeta(
    loader=MSClapWrapper,
    name="microsoft/msclap-2023",
    languages=["eng-Latn"],
    revision="c47d441165daa21986ead0850660917636a81775",  # microsoft/msclap
    release_date="2023-09-01",
    modalities=["audio", "text"],
    n_parameters=160_000_000,
    memory_usage_mb=610,
    max_tokens=None,
    embed_dim=1024,
    license="mit",
    open_weights=True,
    public_training_code="https://github.com/microsoft/CLAP",
    public_training_data="https://github.com/microsoft/CLAP",
    framework=["PyTorch"],
    reference="https://github.com/microsoft/CLAP",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={
        "FSD50K",
        "ClothoA2TRetrieval",
        "AudioCapsA2TRetrieval",
    },
    citation="""
@inproceedings{elizalde_natural_2024,
  author = {Elizalde, Benjamin and Deshmukh, Soham and Wang, Huaming},
  booktitle = {ICASSP 2024 - 2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  doi = {10.1109/icassp48485.2024.10448504},
  month = {Apr},
  pages = {336–340},
  publisher = {IEEE},
  title = {Natural Language Supervision For General-Purpose Audio Representations},
  url = {https://doi.org/10.1109/icassp48485.2024.10448504},
  year = {2024},
}
""",
    extra_requirements_groups=[
        "msclap>=1.3.4; python_version < '3.15'",
        "soundfile>=0.13.1",
    ],
)
