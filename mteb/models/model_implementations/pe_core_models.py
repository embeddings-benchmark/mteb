from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ScoringFunction

if TYPE_CHECKING:
    import torch
    from PIL import Image
    from torch.utils.data import DataLoader

    from mteb.types import BatchedInput


class PECoreEncoder(AbsEncoder):
    """Meta Perception Encoder (PE-Core) vision-language wrapper via OpenCLIP safetensors."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        import json
        import tempfile
        from pathlib import Path

        import open_clip
        from huggingface_hub import snapshot_download
        from sentence_transformers.util import get_device_name

        self.model_name = model_name
        self.device = device or get_device_name()
        path = Path(
            snapshot_download(
                model_name,
                revision=revision,
                allow_patterns=[
                    "open_clip_config.json",
                    "open_clip_model.safetensors",
                ],
            )
        )
        config = json.loads(
            (path / "open_clip_config.json").read_text(encoding="utf-8")
        )
        reg_name = f"mteb_{model_name.replace('/', '_')}_{revision[:8]}"
        if open_clip.get_model_config(reg_name) is None:
            with tempfile.TemporaryDirectory() as tmp_dir:
                cfg_file = Path(tmp_dir) / f"{reg_name}.json"
                cfg_file.write_text(json.dumps(config["model_cfg"]), encoding="utf-8")
                open_clip.add_model_config(cfg_file)
        preprocess_cfg = config.get("preprocess_cfg", {})
        preprocess_kwargs = {
            f"image_{key}": preprocess_cfg[key]
            for key in ("mean", "std", "interpolation", "resize_mode")
            if key in preprocess_cfg
        }
        model, preprocess = open_clip.create_model_from_pretrained(
            reg_name,
            pretrained=str(path / "open_clip_model.safetensors"),
            device=self.device,
            **preprocess_kwargs,
        )
        self.model: Any = model
        self.preprocess: Any = preprocess
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(reg_name)

    def _encode_images(self, images: list[Image.Image]) -> torch.Tensor:
        import torch

        pixel_values = torch.stack(
            [self.preprocess(img.convert("RGB")) for img in images]
        ).to(self.device)
        features = self.model.encode_image(pixel_values)
        return torch.nn.functional.normalize(features.float(), dim=-1)

    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        import torch

        tokens = torch.as_tensor(self.tokenizer(texts)).to(self.device)
        features = self.model.encode_text(tokens)
        return torch.nn.functional.normalize(features.float(), dim=-1)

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
                has_image = "image" in batch
                has_text = "text" in batch
                if not has_image and not has_text:
                    raise ValueError("PECoreEncoder requires image or text inputs.")

                batch_size = len(batch["image"] if has_image else batch["text"])
                row_vectors: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

                if has_image:
                    valid_img_idx = [
                        i for i, img in enumerate(batch["image"]) if img is not None
                    ]
                    if valid_img_idx:
                        img_feats = self._encode_images(
                            [batch["image"][i] for i in valid_img_idx]
                        )
                        for pos, row_idx in enumerate(valid_img_idx):
                            row_vectors[row_idx].append(img_feats[pos])

                if has_text:
                    valid_txt_idx = [
                        i for i, txt in enumerate(batch["text"]) if txt is not None
                    ]
                    if valid_txt_idx:
                        txt_feats = self._encode_texts(
                            [batch["text"][i] for i in valid_txt_idx]
                        )
                        for pos, row_idx in enumerate(valid_txt_idx):
                            row_vectors[row_idx].append(txt_feats[pos])

                fused = []
                for vecs in row_vectors:
                    if not vecs:
                        raise ValueError(
                            "Encountered row with neither image nor text input."
                        )
                    if len(vecs) == 1:
                        fused.append(vecs[0])
                    else:
                        mean_vec = torch.stack(vecs).mean(dim=0)
                        fused.append(torch.nn.functional.normalize(mean_vec, dim=-1))
                outputs.append(torch.stack(fused).cpu())

        return torch.cat(outputs, dim=0)


_PE_CORE_CITATION = """@inproceedings{bolya_perception_2025,
  author = {Bolya, Daniel and Huang, Po-Yao and Sun, Peize and Cho, Jang Hyun and Madotto, Andrea and Wei, Chen and Ma, Tengyu and Zhi, Jiale and Rajasegaran, Jathushan and Bangalath, Hanoona and Wang, Junke and Monteiro, Marco and Xu, Hu and Dong, Shiyu and Ravi, Nikhila and Li, Shang-Wen and Dollar, Piotr and Feichtenhofer, Christoph},
  booktitle = {Advances in Neural Information Processing Systems 38},
  doi = {10.52202/085713-2036},
  pages = {67743--67796},
  publisher = {Neural Information Processing Systems Foundation, Inc. (NeurIPS)},
  title = {Perception Encoder: The best visual embeddings are not at the output of the network},
  url = {https://doi.org/10.52202/085713-2036},
  year = {2025},
}"""

_PE_CORE_TRAINING_DATASETS: set[str] = set(
    # MetaCLIP (5.4B image-text pairs) and Perception Video Dataset (PVD, 1M video-caption pairs)
)

pe_core_t_16_384 = ModelMeta(
    loader=PECoreEncoder,
    name="timm/PE-Core-T-16-384",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="7fe539ed578ac49a1c2b4f946e4b0747704c825a",
    release_date="2025-07-01",
    modalities=["image", "text"],
    n_parameters=69_546_113,
    n_embedding_parameters=25_296_896,
    memory_usage_mb=265,
    max_tokens=32,
    embed_dim=512,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/facebookresearch/perception_models",
    public_training_data=None,
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/timm/PE-Core-T-16-384",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_PE_CORE_TRAINING_DATASETS,
    adapted_from="facebook/PE-Core-T16-384",
    extra_requirements_groups=["open_clip_torch>=2.31.0,<5", "timm>=1.0.18,<1.1.0"],
    citation=_PE_CORE_CITATION,
)

pe_core_s_16_384 = ModelMeta(
    loader=PECoreEncoder,
    name="timm/PE-Core-S-16-384",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="3249a38eb1c432ec19231c6fe1774acb6a4e4efe",
    release_date="2025-07-01",
    modalities=["image", "text"],
    n_parameters=87_188_225,
    n_embedding_parameters=25_296_896,
    memory_usage_mb=333,
    max_tokens=32,
    embed_dim=512,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/facebookresearch/perception_models",
    public_training_data=None,
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/timm/PE-Core-S-16-384",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_PE_CORE_TRAINING_DATASETS,
    adapted_from="facebook/PE-Core-S16-384",
    extra_requirements_groups=["open_clip_torch>=2.31.0,<5", "timm>=1.0.18,<1.1.0"],
    citation=_PE_CORE_CITATION,
)

pe_core_b_16 = ModelMeta(
    loader=PECoreEncoder,
    name="timm/PE-Core-B-16",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="0038414f37721c5eafc1a5e0da802d291c909de3",
    release_date="2025-04-17",
    modalities=["image", "text"],
    n_parameters=447_660_545,
    n_embedding_parameters=50_593_792,
    memory_usage_mb=1708,
    max_tokens=32,
    embed_dim=1024,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/facebookresearch/perception_models",
    public_training_data=None,
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/timm/PE-Core-B-16",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_PE_CORE_TRAINING_DATASETS,
    adapted_from="facebook/PE-Core-B16-224",
    extra_requirements_groups=["open_clip_torch>=2.31.0,<5", "timm>=1.0.18,<1.1.0"],
    citation=_PE_CORE_CITATION,
)

pe_core_l_14_336 = ModelMeta(
    loader=PECoreEncoder,
    name="timm/PE-Core-L-14-336",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="8eff41b3f687e50a323662c2dda5eb3588c6dd35",
    release_date="2025-04-17",
    modalities=["image", "text"],
    n_parameters=671_138_817,
    n_embedding_parameters=50_593_792,
    memory_usage_mb=2560,
    max_tokens=32,
    embed_dim=1024,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/facebookresearch/perception_models",
    public_training_data=None,
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/timm/PE-Core-L-14-336",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_PE_CORE_TRAINING_DATASETS,
    adapted_from="facebook/PE-Core-L14-336",
    extra_requirements_groups=["open_clip_torch>=2.31.0,<5", "timm>=1.0.18,<1.1.0"],
    citation=_PE_CORE_CITATION,
)

pe_core_bigg_14_448 = ModelMeta(
    loader=PECoreEncoder,
    name="timm/PE-Core-bigG-14-448",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="17aa0c25addfa14198fa2ff73d845a22d433432e",
    release_date="2025-04-17",
    modalities=["image", "text"],
    n_parameters=2_419_267_841,
    n_embedding_parameters=63_242_240,
    memory_usage_mb=9229,
    max_tokens=72,
    embed_dim=1280,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/facebookresearch/perception_models",
    public_training_data=None,
    framework=["PyTorch", "safetensors"],
    reference="https://huggingface.co/timm/PE-Core-bigG-14-448",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_PE_CORE_TRAINING_DATASETS,
    adapted_from="facebook/PE-Core-G14-448",
    extra_requirements_groups=["open_clip_torch>=2.31.0,<5", "timm>=1.0.18,<1.1.0"],
    citation=_PE_CORE_CITATION,
)
