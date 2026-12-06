from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import AudioCollator
from mteb.models.model_meta import ScoringFunction

if TYPE_CHECKING:
    import torch
    from open_clip.audio.naflex_audio import AudioNaFlexPatchify
    from torch.utils.data import DataLoader

    from mteb.types import BatchedInput


def _fold_all_caps(text: str) -> str:
    """Lowercase text written entirely in capitals (three or more words), as the model card recommends.

    The tokenizer is case-sensitive and the training captions use sentence case, so all-caps text (e.g. some
    speech transcripts) splits into rare pieces. An uncased script with a Latin acronym (Korean, Persian, ...)
    is also `isupper()`, so text is folded only if most of its letters belong to a cased script.
    https://huggingface.co/laion/clap2-large-audioxl-s1B#input-notes
    """
    if not (text.isupper() and len(text.split()) >= 3):
        return text
    letters = [c for c in text if c.isalpha()]
    cased = sum(c.isupper() or c.islower() for c in letters)
    return text.lower() if cased * 2 >= len(letters) else text


class _Clap2AudioCollator(AudioCollator):
    """Decodes only the audio the token cap keeps, resamples it like `AudioCollator`, then runs OpenCLIP's log-mel
    patchify and pads the batch to its longest clip (`patch_valid` masks the padding, so each clip embeds as if
    alone). This CPU work runs in the DataLoader workers.
    """

    def __init__(self, transform: AudioNaFlexPatchify) -> None:
        super().__init__(target_sampling_rate=transform.target_sr)
        self.transform = transform
        cfg = transform.cfg
        kept_frames = (
            transform.max_audio_tokens
            // (cfg.n_mels // cfg.patch_freq)
            * cfg.patch_time
        )
        # plus 1 s, so the resampler and the STFT window see the same samples as with the whole clip
        self.max_seconds = kept_frames * cfg.hop_size / cfg.sample_rate + 1.0

    def __call__(self, inputs: list[dict[str, Any]]) -> BatchedInput:
        import torch
        from torch.nn.utils.rnn import pad_sequence

        for row in inputs:
            audio = row["audio"]
            if isinstance(audio, dict):  # tasks that hand over decoded audio
                keep = int(self.max_seconds * audio["sampling_rate"])
                row["audio"] = {
                    "array": np.asarray(audio["array"])[..., :keep],
                    "sampling_rate": audio["sampling_rate"],
                }
                continue
            samples = audio.get_samples_played_in_range(0, self.max_seconds)
            # mono as `datasets` decodes it: the mean over channels
            row["audio"] = {
                "array": np.mean(samples.data.numpy(), axis=0),
                "sampling_rate": samples.sample_rate,
            }
        batch = super().__call__(inputs)
        patches = [
            self.transform(
                (
                    torch.as_tensor(clip["array"], dtype=torch.float32),
                    clip["sampling_rate"],
                )
            )
            for clip in batch["audio"]
        ]
        batch["audio"] = {
            key: pad_sequence([item[key] for item in patches], batch_first=True)
            for key in patches[0]
        }
        return batch


class Clap2Encoder(AbsEncoder):
    """LAION CLAP2 audio and text towers with OpenCLIP's native preprocessing.

    The read-out follows the paper's evaluation and the model card: audio is cut to the model's `audio_seq_len`
    (the first 30 s, the longest training clips), embeddings are returned as OpenCLIP gives them (not normalised),
    and all-caps text is lowercased.
    """

    def __init__(
        self, model_name: str, revision: str, device: str | None = None, **kwargs: Any
    ) -> None:
        import open_clip
        from huggingface_hub import snapshot_download
        from sentence_transformers.util import get_device_name

        self.device = device or get_device_name()
        path = snapshot_download(
            model_name,
            revision=revision,
            allow_patterns=[
                "open_clip_config.json",
                "open_clip_model.safetensors",
                "open_clip_tiktoken/*",
            ],
        )
        source = f"local-dir:{path}"
        self.model, transform_factory = open_clip.create_model_from_pretrained(
            source, device=self.device
        )
        self.model.eval()
        self.transform = transform_factory(
            max_seq_len=self.model.audio.cfg.audio_seq_len
        )
        self.tokenizer = open_clip.get_tokenizer(source)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        import torch

        if "audio" in getattr(inputs.dataset, "features", ()):
            inputs.collate_fn = _Clap2AudioCollator(self.transform)

        outputs = []
        with torch.inference_mode():
            for batch in tqdm(inputs, disable=not show_progress_bar):
                vectors = []
                if "audio" in batch:
                    features = {
                        key: value.to(self.device)
                        for key, value in batch["audio"].items()
                    }
                    vectors.append(self.model.encode_audio(features))
                if "text" in batch:
                    texts = [_fold_all_caps(text) for text in batch["text"]]
                    tokens = self.tokenizer(texts).to(self.device)
                    vectors.append(self.model.encode_text(tokens))
                if not vectors:
                    raise ValueError("CLAP2 requires text or audio.")
                outputs.append(torch.stack(vectors).mean(dim=0).cpu())
        return torch.cat(outputs)


_CLAP2_CITATION = """@misc{wijngaard_laion-audio-xl_2026,
  title={LAION-Audio-XL: A Web-Scale Corpus and Scaling Studies for Contrastive Language-Audio Pretraining},
  author={Gijs Wijngaard and Felix Förster and Ross Wightman and Marianna Nezhurina and Christoph Schuhmann and Jenia Jitsev and A. Sophia Koepke},
  year={2026},
  eprint={2611.11592},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  url={https://arxiv.org/abs/2611.11592}
}"""


clap2_xxs = ModelMeta(
    loader=Clap2Encoder,
    name="laion/clap2-xxs-audioxl-s1B",
    revision="2557ac6ae340055f69cf6c2213899a123817d776",
    release_date="2026-11-05",
    languages=["eng-Latn"],
    modalities=["audio", "text"],
    n_parameters=27_293_041,
    n_embedding_parameters=11_258_240,
    memory_usage_mb=104,
    max_tokens=256,
    embed_dim=224,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/clap2",
    public_training_data="https://huggingface.co/datasets/laion/laion-audio-xl",
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/laion/clap2-xxs-audioxl-s1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    extra_requirements_groups=["clap2"],
    citation=_CLAP2_CITATION,
)

clap2_xs = ModelMeta(
    loader=Clap2Encoder,
    name="laion/clap2-xs-audioxl-s1B",
    revision="6161f029d086c8872f586980d3a896fe59e30b7c",
    release_date="2026-11-05",
    languages=["eng-Latn"],
    modalities=["audio", "text"],
    n_parameters=48_307_585,
    n_embedding_parameters=16_083_200,
    memory_usage_mb=184,
    max_tokens=256,
    embed_dim=320,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/clap2",
    public_training_data="https://huggingface.co/datasets/laion/laion-audio-xl",
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/laion/clap2-xs-audioxl-s1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    extra_requirements_groups=["clap2"],
    citation=_CLAP2_CITATION,
)

clap2_small = ModelMeta(
    loader=Clap2Encoder,
    name="laion/clap2-small-audioxl-s1B",
    revision="c36ea6e8f98edc0e2ae847c6cf534f72655337d0",
    release_date="2026-11-05",
    languages=["eng-Latn"],
    modalities=["audio", "text"],
    n_parameters=103_896_961,
    n_embedding_parameters=25_733_120,
    memory_usage_mb=396,
    max_tokens=256,
    embed_dim=512,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/clap2",
    public_training_data="https://huggingface.co/datasets/laion/laion-audio-xl",
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/laion/clap2-small-audioxl-s1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    extra_requirements_groups=["clap2"],
    citation=_CLAP2_CITATION,
)

clap2_medium = ModelMeta(
    loader=Clap2Encoder,
    name="laion/clap2-medium-audioxl-s1B",
    revision="e4cfb5be492691f1da7104b0d02b9de1596782db",
    release_date="2026-11-05",
    languages=["eng-Latn"],
    modalities=["audio", "text"],
    n_parameters=152_766_657,
    n_embedding_parameters=32_166_400,
    memory_usage_mb=583,
    max_tokens=256,
    embed_dim=640,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/clap2",
    public_training_data="https://huggingface.co/datasets/laion/laion-audio-xl",
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/laion/clap2-medium-audioxl-s1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    extra_requirements_groups=["clap2"],
    citation=_CLAP2_CITATION,
)

clap2_large = ModelMeta(
    loader=Clap2Encoder,
    name="laion/clap2-large-audioxl-s1B",
    revision="38a427312cb449e7e07ded2f79c3ccbec3d5c727",
    release_date="2026-11-05",
    languages=["eng-Latn"],
    modalities=["audio", "text"],
    n_parameters=340_073_857,
    n_embedding_parameters=48_249_600,
    memory_usage_mb=1_297,
    max_tokens=256,
    embed_dim=960,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/LAION-AI/clap2",
    public_training_data="https://huggingface.co/datasets/laion/laion-audio-xl",
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/laion/clap2-large-audioxl-s1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    extra_requirements_groups=["clap2"],
    citation=_CLAP2_CITATION,
)
