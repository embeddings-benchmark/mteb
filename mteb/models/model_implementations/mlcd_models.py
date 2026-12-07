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


class MLCDWrapper(AbsEncoder):
    """Wrapper for DeepGlint Multi-Label Cluster Discrimination (MLCD) vision encoders."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        from sentence_transformers.util import get_device_name
        from transformers import AutoImageProcessor, AutoModel

        self.model_name = model_name
        self.device = device or get_device_name()
        self.model = (
            AutoModel.from_pretrained(model_name, revision=revision)
            .to(self.device)
            .eval()
        )
        self.processor = AutoImageProcessor.from_pretrained(
            model_name, revision=revision
        )

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor:
        import torch

        all_image_embeddings = []
        with torch.inference_mode():
            for batch in tqdm(
                inputs, disable=not show_progress_bar, desc="Image Encoding"
            ):
                if "image" not in batch:
                    raise ValueError("MLCDWrapper only supports image inputs.")
                images = [img.convert("RGB") for img in batch["image"]]
                pixel_inputs = self.processor(images=images, return_tensors="pt")
                pixel_inputs = {k: v.to(self.device) for k, v in pixel_inputs.items()}
                outputs = self.model(**pixel_inputs)
                features = outputs.pooler_output
                all_image_embeddings.append(features.float().cpu())

        return torch.cat(all_image_embeddings, dim=0)


_MLCD_CITATION = """@inproceedings{an_multi-label_2024,
  author = {An, Xiang and Yang, Kaicheng and Dai, Xiangzi and Feng, Ziyong and Deng, Jiankang},
  booktitle = {Computer Vision -- ECCV 2024},
  doi = {10.1007/978-3-031-73383-3_25},
  isbn = {9783031733833},
  pages = {428--444},
  publisher = {Springer Nature Switzerland},
  title = {Multi-label Cluster Discrimination for Visual Representation Learning},
  url = {https://doi.org/10.1007/978-3-031-73383-3_25},
  year = {2024},
}"""

_MLCD_TRAINING_DATASETS: set[str] = set(
    # LAION-400M and COYO-700M
)

mlcd_vit_base_patch32_224 = ModelMeta(
    loader=MLCDWrapper,
    name="DeepGlint-AI/mlcd-vit-base-patch32-224",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="0862ef00ecb5825c1c79ab5944ceea56a5605113",
    release_date="2024-11-04",
    modalities=["image"],
    n_parameters=87_456_000,
    n_embedding_parameters=0,
    memory_usage_mb=334,
    max_tokens=None,
    embed_dim=768,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/deepglint/unicom/tree/main/mlcd",
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/DeepGlint-AI/mlcd-vit-base-patch32-224",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_MLCD_TRAINING_DATASETS,
    citation=_MLCD_CITATION,
)

mlcd_vit_large_patch14_336 = ModelMeta(
    loader=MLCDWrapper,
    name="DeepGlint-AI/mlcd-vit-large-patch14-336",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="bd75627f99f12c1d2e0a40ed8c9d1f129b54405e",
    release_date="2024-10-11",
    modalities=["image"],
    n_parameters=303_507_456,
    n_embedding_parameters=0,
    memory_usage_mb=1158,
    max_tokens=None,
    embed_dim=1024,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/deepglint/unicom/tree/main/mlcd",
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/DeepGlint-AI/mlcd-vit-large-patch14-336",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_MLCD_TRAINING_DATASETS,
    citation=_MLCD_CITATION,
)

mlcd_vit_bigg_patch14_224 = ModelMeta(
    loader=MLCDWrapper,
    name="DeepGlint-AI/mlcd-vit-bigG-patch14-224",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="6baea009743685f39bc67922ecc3db16e8a6fd0a",
    release_date="2025-02-01",
    modalities=["image"],
    n_parameters=1_842_349_748,
    n_embedding_parameters=0,
    memory_usage_mb=7028,
    max_tokens=None,
    embed_dim=1664,
    license="mit",
    open_weights=True,
    public_training_code="https://github.com/deepglint/unicom/tree/main/mlcd",
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/DeepGlint-AI/mlcd-vit-bigG-patch14-224",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_MLCD_TRAINING_DATASETS,
    citation=_MLCD_CITATION,
)

mlcd_vit_bigg_patch14_336 = ModelMeta(
    loader=MLCDWrapper,
    name="DeepGlint-AI/mlcd-vit-bigG-patch14-336",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="2ddb78b3b2e5c578aa9afbe1821d11ae3719d749",
    release_date="2025-01-26",
    modalities=["image"],
    n_parameters=1_842_349_748,
    n_embedding_parameters=0,
    memory_usage_mb=7028,
    max_tokens=None,
    embed_dim=1664,
    license="mit",
    open_weights=True,
    public_training_code="https://github.com/deepglint/unicom/tree/main/mlcd",
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/DeepGlint-AI/mlcd-vit-bigG-patch14-336",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_MLCD_TRAINING_DATASETS,
    citation=_MLCD_CITATION,
)

mlcd_vit_bigg_patch14_448 = ModelMeta(
    loader=MLCDWrapper,
    name="DeepGlint-AI/mlcd-vit-bigG-patch14-448",
    model_type=["dense"],
    languages=["eng-Latn"],
    revision="4a9e11ca0052ee930f2a180fa716cd47287e801e",
    release_date="2025-02-12",
    modalities=["image"],
    n_parameters=1_842_349_748,
    n_embedding_parameters=0,
    memory_usage_mb=7028,
    max_tokens=None,
    embed_dim=1664,
    license="mit",
    open_weights=True,
    public_training_code="https://github.com/deepglint/unicom/tree/main/mlcd",
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/DeepGlint-AI/mlcd-vit-bigG-patch14-448",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=_MLCD_TRAINING_DATASETS,
    citation=_MLCD_CITATION,
)
