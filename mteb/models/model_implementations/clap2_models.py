from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ScoringFunction

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.types import BatchedInput
    from mteb.types._encoder_io import AudioInputItem


class Clap2Encoder(AbsEncoder):
    """LAION CLAP2 audio and text towers with OpenCLIP's native preprocessing."""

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
        self.transform = transform_factory()
        self.tokenizer = open_clip.get_tokenizer(source)

    def _encode_audio(self, clips: list[AudioInputItem]) -> torch.Tensor:
        import torch
        from torch.nn.utils.rnn import pad_sequence

        items = [
            self.transform(
                (
                    torch.as_tensor(clip["array"], dtype=torch.float32),
                    clip["sampling_rate"],
                )
            )
            for clip in clips
        ]
        # Pad patch coordinates and their validity mask along with the patches.
        batch = {
            key: pad_sequence([item[key] for item in items], batch_first=True).to(
                self.device
            )
            for key in items[0]
        }
        return self.model.encode_audio(batch, normalize=True)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        import torch

        outputs = []
        with torch.inference_mode():
            for batch in tqdm(inputs, disable=not show_progress_bar):
                vectors = []
                if "audio" in batch:
                    vectors.append(self._encode_audio(batch["audio"]))
                if "text" in batch:
                    tokens = self.tokenizer(batch["text"]).to(self.device)
                    vectors.append(self.model.encode_text(tokens, normalize=True))
                if not vectors:
                    raise ValueError("CLAP2 requires text or audio.")
                outputs.append(torch.stack(vectors).mean(dim=0).cpu())
        return torch.cat(outputs)


def _clap2_meta(
    size: str, revision: str, dim: int, parameters: int, release_date: str
) -> ModelMeta:
    name = f"laion/clap2-{size}-audioxl-s1B"
    return ModelMeta(
        loader=Clap2Encoder,
        name=name,
        revision=revision,
        release_date=release_date,
        languages=["eng-Latn"],
        modalities=["audio", "text"],
        n_parameters=parameters,
        n_embedding_parameters=50260 * dim,
        memory_usage_mb=round(parameters * 4 / 1024**2),
        max_tokens=256,
        embed_dim=dim,
        license="apache-2.0",
        open_weights=True,
        public_training_code="https://github.com/LAION-AI/clap2",
        public_training_data="https://huggingface.co/datasets/laion/laion-audio-xl",
        framework=["PyTorch", "safetensors"],
        reference=f"https://huggingface.co/{name}",
        similarity_fn_name=ScoringFunction.COSINE,
        use_instructions=False,
        training_datasets=None,
        extra_requirements_groups=["clap2"],
        citation="""@misc{wijngaard2026laionaudioxl,
  title={LAION-Audio-XL: A Web-Scale Corpus and Scaling Studies for Contrastive Language-Audio Pretraining},
  author={Gijs Wijngaard and Felix Förster and Ross Wightman and Marianna Nezhurina and Christoph Schuhmann and Jenia Jitsev and A. Sophia Koepke},
  year={2026},
  eprint={2611.11592},
  archivePrefix={arXiv},
  primaryClass={cs.SD},
  url={https://arxiv.org/abs/2611.11592}
}""",
    )


clap2_xxs = _clap2_meta(
    "xxs", "2557ac6ae340055f69cf6c2213899a123817d776", 224, 27_293_041, "2026-12-02"
)

clap2_xs = _clap2_meta(
    "xs", "6161f029d086c8872f586980d3a896fe59e30b7c", 320, 48_307_585, "2026-12-02"
)

clap2_small = _clap2_meta(
    "small", "c36ea6e8f98edc0e2ae847c6cf534f72655337d0", 512, 103_896_961, "2026-12-02"
)

clap2_medium = _clap2_meta(
    "medium", "e4cfb5be492691f1da7104b0d02b9de1596782db", 640, 152_766_657, "2026-12-02"
)

clap2_large = _clap2_meta(
    "large", "38a427312cb449e7e07ded2f79c3ccbec3d5c727", 960, 340_073_857, "2026-12-02"
)
