from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import AudioCollator, fixed_numpy_seed
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType
    from mteb.types._encoder_io import AudioInput, TextInput


class ClapZeroShotWrapper(AbsEncoder):
    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        **kwargs: Any,
    ):
        import torch
        from transformers import ClapModel, ClapProcessor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device = device
        self.model = ClapModel.from_pretrained(model_name, revision=revision).to(
            self.device
        )
        self.processor = ClapProcessor.from_pretrained(model_name, revision=revision)
        # CLAP's expected sampling rate. If the input audio is not sampled at this rate,
        # it will raise a ValueError similar to: ValueError: The model corresponding to
        # this feature extractor: ClapFeatureExtractor was trained using a sampling rate
        # of 48000. Please make sure that the provided `raw_speech` input was sampled
        # with 48000 and not 44100.
        self.sampling_rate = self.processor.feature_extractor.sampling_rate

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        import torch
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        # rand_trunc picks a random crop of anything over nb_max_samples, so the
        # same clip scores differently each run; cutting there keeps it on the
        # deterministic repeatpad branch. fusion is the checkpoint's own
        # long-audio path, so it is left whole.
        fe = self.processor.feature_extractor
        inputs.collate_fn = AudioCollator(
            target_sampling_rate=self.sampling_rate,
            max_samples=(None if fe.truncation == "fusion" else fe.nb_max_samples),
        )

        all_features = []
        for batch in tqdm(
            inputs,
            disable=not show_progress_bar,
        ):
            clips = []
            for audio in batch["audio"]:
                # laion_clap rounds every clip to 16-bit, in training and inference
                # https://github.com/LAION-AI/CLAP/blob/1fd4c37df5ffbfcfbad5415c170bc66cf94c9994/src/laion_clap/hook.py#L176-L178
                int16 = (np.clip(audio["array"], -1.0, 1.0) * 32767.0).astype(np.int16)
                array = int16 / np.float32(32767.0)
                # fusion picks random chunks of long clips; seeding each clip
                # alone keeps its embedding independent of its batch-mates
                # https://github.com/huggingface/transformers/blob/2df80c4f5863192f1d4cc698bd4f1e1d254e14ba/src/transformers/models/clap/feature_extraction_clap.py#L188-L190
                with fixed_numpy_seed():
                    clip = self.processor(
                        audio=array,
                        sampling_rate=self.sampling_rate,
                        return_tensors="pt",
                    )  # no padding=/truncation=: keeps the checkpoint's own setting
                if fe.truncation == "fusion":
                    # the extractor marks a random clip as long when none is
                    # (a training trick); at inference only clips over the
                    # window are fused, as in laion_clap
                    # https://github.com/huggingface/transformers/blob/2df80c4f5863192f1d4cc698bd4f1e1d254e14ba/src/transformers/models/clap/feature_extraction_clap.py#L348-L350
                    clip["is_longer"][:] = len(array) > fe.nb_max_samples
                clips.append(clip)
            features = {k: torch.cat([c[k] for c in clips]) for k in clips[0]}
            features = {k: v.to(self.device) for k, v in features.items()}

            with torch.no_grad():
                audio_features = self.model.get_audio_features(**features)
                if isinstance(audio_features, BaseModelOutputWithPooling):
                    audio_features = audio_features.pooler_output
                audio_features = audio_features / audio_features.norm(  # noqa: PLR6104
                    dim=-1, keepdim=True
                )
                all_features.append(audio_features.cpu().detach().numpy())

        return np.vstack(all_features)

    def get_text_embeddings(
        self,
        inputs: DataLoader[TextInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        from transformers.modeling_outputs import BaseModelOutputWithPooling

        text_embeddings = []
        for batch in tqdm(
            inputs, disable=not show_progress_bar, desc="Processing text batches"
        ):
            texts = batch["text"]
            inputs = self.processor(
                text=texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                # laion_clap's text context length
                # https://github.com/LAION-AI/CLAP/blob/1fd4c37df5ffbfcfbad5415c170bc66cf94c9994/src/laion_clap/hook.py#L64-L72
                max_length=77,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            text_features = self.model.get_text_features(**inputs)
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


# Model metadata
clap_htsat_fused = ModelMeta(
    loader=ClapZeroShotWrapper,
    name="laion/clap-htsat-fused",
    languages=["eng-Latn"],
    revision="cca9e288ab447cee67d9ada1f85ddb46500f1401",
    release_date="2023-05-22",
    modalities=["audio", "text"],
    n_parameters=153_507_530,
    n_embedding_parameters=38603520,
    memory_usage_mb=586,  # Calculated using model.calculate_memory_usage_mb()
    max_tokens=float("inf"),
    embed_dim=512,  # The project_dim in config.json is 512
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/CLAP",
    public_training_data="https://github.com/LAION-AI/audio-dataset/tree/main/laion-audio-630k",
    framework=["PyTorch"],
    reference="https://huggingface.co/laion/clap-htsat-fused",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=set(
        # LAION-Audio-630K (not in MTEB)
    ),
    citation="""
@inproceedings{wu_large-scale_2023,
  author = {Wu, Yusong and Chen, Ke and Zhang, Tianyu and Hui, Yuchen and Berg-Kirkpatrick, Taylor and Dubnov, Shlomo},
  booktitle = {ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  doi = {10.1109/icassp49357.2023.10095969},
  month = {June},
  pages = {1–5},
  publisher = {IEEE},
  title = {Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation},
  url = {https://doi.org/10.1109/icassp49357.2023.10095969},
  year = {2023},
}
""",
)


clap_htsat_unfused = ModelMeta(
    loader=ClapZeroShotWrapper,
    name="laion/clap-htsat-unfused",
    languages=["eng-Latn"],
    revision="8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a",
    release_date="2023-05-22",
    modalities=["audio", "text"],
    n_parameters=153_492_890,
    n_embedding_parameters=38603520,
    memory_usage_mb=586,  # Calculated using model.calculate_memory_usage_mb()
    max_tokens=float("inf"),
    embed_dim=512,  # The project_dim in config.json is 512
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/CLAP",
    public_training_data="https://github.com/LAION-AI/audio-dataset/tree/main/laion-audio-630k",
    framework=["PyTorch"],
    reference="https://huggingface.co/laion/clap-htsat-unfused",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=set(
        # LAION-Audio-630K (not in MTEB)
    ),
    citation="""
@inproceedings{wu_large-scale_2023,
  author = {Wu, Yusong and Chen, Ke and Zhang, Tianyu and Hui, Yuchen and Berg-Kirkpatrick, Taylor and Dubnov, Shlomo},
  booktitle = {ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  doi = {10.1109/icassp49357.2023.10095969},
  month = {June},
  pages = {1–5},
  publisher = {IEEE},
  title = {Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation},
  url = {https://doi.org/10.1109/icassp49357.2023.10095969},
  year = {2023},
}
""",
)

larger_clap_general = ModelMeta(
    loader=ClapZeroShotWrapper,
    name="laion/larger_clap_general",
    languages=["eng-Latn"],
    revision="ada0c23a36c4e8582805bb38fec3905903f18b41",
    release_date="2023-05-22",
    modalities=["audio", "text"],
    n_parameters=193_913_882,  # Calculated using torch.numel(model.parameters())
    memory_usage_mb=740,  # Calculated using model.calculate_memory_usage_mb()
    max_tokens=float("inf"),
    embed_dim=512,  # The project_dim (for even larger clap general) in config.json is 512
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/CLAP",
    public_training_data="https://github.com/LAION-AI/audio-dataset/tree/main/laion-audio-630k",
    framework=["PyTorch"],
    reference="https://huggingface.co/laion/larger_clap_general",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=set(
        # LAION-Audio-630K (not in MTEB)
    ),
    citation="""
@inproceedings{wu_large-scale_2023,
  author = {Wu, Yusong and Chen, Ke and Zhang, Tianyu and Hui, Yuchen and Berg-Kirkpatrick, Taylor and Dubnov, Shlomo},
  booktitle = {ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  doi = {10.1109/icassp49357.2023.10095969},
  month = {June},
  pages = {1–5},
  publisher = {IEEE},
  title = {Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation},
  url = {https://doi.org/10.1109/icassp49357.2023.10095969},
  year = {2023},
}
""",
)

larger_clap_music = ModelMeta(
    loader=ClapZeroShotWrapper,
    name="laion/larger_clap_music",
    languages=["eng-Latn"],
    revision="a0b4534a14f58e20944452dff00a22a06ce629d1",
    release_date="2023-05-22",
    modalities=["audio", "text"],
    n_parameters=193_913_882,  # Calculated using torch.numel(model.parameters())
    memory_usage_mb=740,  # Calculated using model.calculate_memory_usage_mb()
    max_tokens=float("inf"),
    embed_dim=512,  # The project_dim (for even larger clap general) in config.json is 512
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/CLAP",
    public_training_data="https://github.com/LAION-AI/audio-dataset/tree/main/laion-audio-630k",
    framework=["PyTorch"],
    reference="https://huggingface.co/laion/larger_clap_music",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=set(
        # LAION-Audio-630K (not in MTEB)
    ),
    citation="""
@inproceedings{wu_large-scale_2023,
  author = {Wu, Yusong and Chen, Ke and Zhang, Tianyu and Hui, Yuchen and Berg-Kirkpatrick, Taylor and Dubnov, Shlomo},
  booktitle = {ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  doi = {10.1109/icassp49357.2023.10095969},
  month = {June},
  pages = {1–5},
  publisher = {IEEE},
  title = {Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation},
  url = {https://doi.org/10.1109/icassp49357.2023.10095969},
  year = {2023},
}
""",
)

larger_clap_music_and_speech = ModelMeta(
    loader=ClapZeroShotWrapper,
    name="laion/larger_clap_music_and_speech",
    languages=["eng-Latn"],
    revision="195c3a3e68faebb3e2088b9a79e79b43ddbda76b",
    release_date="2023-05-22",
    modalities=["audio", "text"],
    n_parameters=193_913_882,  # Calculated using torch.numel(model.parameters())
    memory_usage_mb=740,  # Calculated using model.calculate_memory_usage_mb()
    max_tokens=float("inf"),
    embed_dim=512,  # The project_dim (for even larger clap general) in config.json is 512
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/CLAP",
    public_training_data="https://github.com/LAION-AI/audio-dataset/tree/main/laion-audio-630k",
    framework=["PyTorch"],
    reference="https://huggingface.co/laion/larger_clap_music_and_speech",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=set(
        # LAION-Audio-630K (not in MTEB)
    ),
    citation="""
@inproceedings{wu_large-scale_2023,
  author = {Wu, Yusong and Chen, Ke and Zhang, Tianyu and Hui, Yuchen and Berg-Kirkpatrick, Taylor and Dubnov, Shlomo},
  booktitle = {ICASSP 2023 - 2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  doi = {10.1109/icassp49357.2023.10095969},
  month = {June},
  pages = {1–5},
  publisher = {IEEE},
  title = {Large-Scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation},
  url = {https://doi.org/10.1109/icassp49357.2023.10095969},
  year = {2023},
}
""",
)


clap_large_v2 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={
        "trust_remote_code": True,
        # 300 s at 16 kHz: chunk_length=300
        # https://huggingface.co/laion/voiceclap-large-v2/blob/main/preprocessor_config.json
        "max_samples": 4_800_000,
    },
    name="laion/voiceclap-large-v2",
    languages=["eng-Latn", "deu-Latn", "fra-Latn", "spa-Latn", "zho-Hans"],
    revision="68ee637005607c8736e70bb5133270b60c1f8228",
    release_date="2026-06-11",
    modalities=["text", "audio"],
    n_parameters=8_931_813_888,
    n_embedding_parameters=544_997_376,
    memory_usage_mb=17043,
    max_tokens=32768,
    embed_dim=3584,
    license="cc-by-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch"],
    reference="https://huggingface.co/laion/voiceclap-large-v2",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets=None,
    adapted_from="LCO-Embedding/LCO-Embedding-Omni-7B",
    # the checkpoint's Qwen2-VL processor needs torchvision and Pillow
    extra_requirements_groups=[
        "image",
        "sentence-transformers>=5.4.0",
        "transformers>=5.3.0",
    ],
)
