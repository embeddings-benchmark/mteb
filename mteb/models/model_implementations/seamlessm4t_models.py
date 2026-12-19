from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import AudioCollator
from mteb.models.model_meta import ScoringFunction

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType
    from mteb.types._encoder_io import AudioInput


class SeamlessM4TWrapper(AbsEncoder):
    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        # 60 s: MAX_INPUT_AUDIO_LENGTH in Meta's M4T v2 demo, not a model config
        # https://github.com/facebookresearch/seamless_communication/blob/main/demo/m4tv2/app.py
        max_audio_length_seconds: float = 60.0,
        **kwargs: Any,
    ):
        import torch
        from transformers import AutoModel, SeamlessM4TFeatureExtractor

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model_name = model_name
        self.device = device
        self.max_audio_length_seconds = max_audio_length_seconds

        model = AutoModel.from_pretrained(model_name, revision=revision)
        self.speech_encoder = model.speech_encoder.to(device).eval()
        self.feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(
            model_name, revision=revision
        )
        self.sampling_rate = self.feature_extractor.sampling_rate
        self.max_samples = int(self.max_audio_length_seconds * self.sampling_rate)
        # v2 uses chunked sliding-window attention; v1 uses unchunked O(B * H * L^2)
        # relative positional attention (~34 GiB at 32 x 60 s) and needs sub-batching.
        self._chunked_attention = (
            getattr(self.speech_encoder.config, "speech_encoder_chunk_size", None)
            is not None
        )

    def get_audio_embeddings(  # noqa: PLR0914
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        inputs.collate_fn = AudioCollator(
            target_sampling_rate=self.sampling_rate, max_samples=self.max_samples
        )
        all_embeddings = []

        for batch in tqdm(inputs, disable=not show_progress_bar):
            full_batch = [audio["array"] for audio in batch["audio"]]
            if self._chunked_attention:
                sub_batches = [full_batch]
            else:
                est_frames = max((len(a) for a in full_batch), default=0) // 320 + 1
                sub_bs = max(1, min(len(full_batch), 4_000_000 // (est_frames**2)))
                sub_batches = [
                    full_batch[i : i + sub_bs]
                    for i in range(0, len(full_batch), sub_bs)
                ]

            for audio_arrays in sub_batches:
                features = self.feature_extractor(
                    audio_arrays,
                    sampling_rate=self.sampling_rate,
                    return_tensors="pt",
                    padding=True,
                )

                input_features = features.input_features.to(self.device)
                attention_mask = (
                    features.attention_mask.to(self.device)
                    if hasattr(features, "attention_mask")
                    else None
                )

                with torch.no_grad():
                    outputs = self.speech_encoder(
                        input_features,
                        attention_mask=attention_mask,
                        output_hidden_states=False,
                    )

                    last_hidden_state = outputs.last_hidden_state

                    # Apply attention-masked pooling to exclude padding tokens
                    if attention_mask is not None:
                        _, hidden_seq_len, _ = last_hidden_state.shape
                        device = last_hidden_state.device

                        # For SeamlessM4T, check if attention mask matches hidden state length
                        if attention_mask.shape[1] != hidden_seq_len:
                            # Calculate downsample ratio and proper hidden lengths
                            input_lengths = attention_mask.sum(dim=1)
                            downsample_ratio = attention_mask.shape[1] / hidden_seq_len
                            hidden_lengths = (
                                input_lengths.float() / downsample_ratio
                            ).long()
                            hidden_lengths = torch.clamp(
                                hidden_lengths, min=0, max=hidden_seq_len
                            )

                            # Create attention mask for hidden states
                            seq_range = torch.arange(
                                hidden_seq_len, device=device
                            ).unsqueeze(0)
                            hidden_attention_mask = (
                                seq_range < hidden_lengths.unsqueeze(1)
                            ).to(last_hidden_state.dtype)
                        else:
                            # Use the attention mask directly if dimensions match
                            hidden_attention_mask = attention_mask.to(
                                last_hidden_state.dtype
                            )

                        # Apply masked mean pooling
                        hidden_attention_mask = hidden_attention_mask.unsqueeze(-1)
                        masked_embeddings = last_hidden_state * hidden_attention_mask
                        valid_tokens = hidden_attention_mask.sum(dim=1)
                        embeddings = masked_embeddings.sum(dim=1) / valid_tokens.clamp(
                            min=1e-9
                        )
                    else:
                        # Fallback to simple mean pooling if no attention mask
                        embeddings = last_hidden_state.mean(dim=1)

                    all_embeddings.append(embeddings.cpu())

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
            raise ValueError("SeamlessM4TWrapper only supports audio inputs.")
        return self.get_audio_embeddings(inputs, **kwargs)


_SEAMLESS_CITATION = """
@misc{communication_seamless_2023,
  doi = {10.48550/arXiv.2312.05187},
  title = {Seamless: Multilingual Expressive and Streaming Speech Translation},
  author = {Seamless Communication and Loïc Barrault and Yu-An Chung and Mariano Coria Meglioli and David Dale and Ning Dong and Mark Duppenthaler and Paul-Ambroise Duquenne and Brian Ellis and Hady Elsahar and Justin Haaheim and John Hoffman and Min-Jae Hwang and Hirofumi Inaguma and Christopher Klaiber and Ilia Kulikov and Pengwei Li and Daniel Licht and Jean Maillard and Ruslan Mavlyutov and Alice Rakotoarison and Kaushik Ram Sadagopan and Abinesh Ramakrishnan and Tuan Tran and Guillaume Wenzek and Yilin Yang and Ethan Ye and Ivan Evtimov and Pierre Fernandez and Cynthia Gao and Prangthip Hansanti and Elahe Kalbassi and Amanda Kallet and Artyom Kozhevnikov and Gabriel Mejia Gonzalez and Robin San Roman and Christophe Touret and Corinne Wong and Carleigh Wood and Bokai Yu and Pierre Andrews and Can Balioglu and Peng-Jen Chen and Marta R. Costa-jussà and Maha Elbayad and Hongyu Gong and Francisco Guzmán and Kevin Heffernan and Somya Jain and Justine Kao and Ann Lee and Xutai Ma and Alex Mourachko and Benjamin Peloquin and Juan Pino and Sravya Popuri and Christophe Ropers and Safiyyah Saleem and Holger Schwenk and Anna Sun and Paden Tomasello and Changhan Wang and Jeff Wang and Skyler Wang and Mary Williamson},
  year = {2023},
  eprint = {2312.05187},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2312.05187},
}
"""

_SEAMLESS_TRAINING_DATASETS = {
    "FleursA2TRetrieval",
    "FleursT2ARetrieval",
    # CoVoST2, CVSS-C, NLLB-200 (not in MTEB)
}

seamless_m4t_medium = ModelMeta(
    loader=SeamlessM4TWrapper,
    name="facebook/hf-seamless-m4t-medium",
    languages=[
        # multilingual: supported languages can be found in the reference
        "eng-Latn"
    ],
    open_weights=True,
    revision="ecf60d4df63baaac3f82ae6a7ad7adcb19dcb26c",
    release_date="2023-08-28",
    max_tokens=None,
    n_parameters=1_209_461_122,
    n_embedding_parameters=262_354_944,
    memory_usage_mb=4614,
    embed_dim=1024,
    license="cc-by-nc-4.0",
    reference="https://huggingface.co/facebook/hf-seamless-m4t-medium",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers"],
    use_instructions=False,
    public_training_code="https://github.com/facebookresearch/seamless_communication",
    public_training_data=None,
    training_datasets=_SEAMLESS_TRAINING_DATASETS,
    superseded_by=None,  # Meta only released a large v2 checkpoint (no medium v2)
    modalities=["audio"],
    citation=_SEAMLESS_CITATION,
    extra_requirements_groups=["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
)

seamless_m4t_large = ModelMeta(
    loader=SeamlessM4TWrapper,
    name="facebook/hf-seamless-m4t-large",
    languages=[
        # multilingual: supported languages can be found in the reference
        "eng-Latn"
    ],
    open_weights=True,
    revision="b8a4df80dce9b34bd3d9b4a82f4abe579f6160a0",
    release_date="2023-09-13",
    max_tokens=None,
    n_parameters=2_359_990_658,
    n_embedding_parameters=262_248_448,
    memory_usage_mb=9003,
    embed_dim=1024,
    license="cc-by-nc-4.0",
    reference="https://huggingface.co/facebook/hf-seamless-m4t-large",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers"],
    use_instructions=False,
    public_training_code="https://github.com/facebookresearch/seamless_communication",
    public_training_data=None,
    training_datasets=_SEAMLESS_TRAINING_DATASETS,
    superseded_by="facebook/seamless-m4t-v2-large",
    modalities=["audio"],
    citation=_SEAMLESS_CITATION,
    extra_requirements_groups=["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
)

seamless_m4t_v2_large = ModelMeta(
    loader=SeamlessM4TWrapper,
    name="facebook/seamless-m4t-v2-large",
    languages=[
        # multilingual: supported languages can be found in the reference
        "eng-Latn"
    ],
    open_weights=True,
    revision="5f8cc790b19fc3f67a61c105133b20b34e3dcb76",
    release_date="2023-11-06",
    max_tokens=None,
    n_parameters=2_300_000_000,
    n_embedding_parameters=262248448,
    memory_usage_mb=8809,
    embed_dim=1024,
    license="cc-by-nc-4.0",
    reference="https://huggingface.co/facebook/seamless-m4t-v2-large",
    similarity_fn_name="cosine",
    framework=["PyTorch"],
    use_instructions=False,
    public_training_code="https://github.com/facebookresearch/seamless_communication",
    public_training_data=None,
    training_datasets=_SEAMLESS_TRAINING_DATASETS,
    modalities=["audio"],
    citation=_SEAMLESS_CITATION,
    extra_requirements_groups=["sentencepiece>=0.2.0", "protobuf>=3.0.0"],
)
