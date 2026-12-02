"""OpenEmbed (https://github.com/UCSC-VLAA/OpenEmbed): multimodal embedding models at 0.8B, 2B, 4B, and 9B parameters.

Inputs follow the input format of training (the model cards): one user turn, the images first, then one text item that
holds the instruction and the text joined by a space; an input without text gets the instruction alone. The
instruction is chosen as mteb chooses it for Qwen3-VL-Embedding: the task's prompt, else "Represent the user's input.",
with a full stop added when it ends without punctuation, for queries and documents alike. Images are resized with PIL
within the evaluated bounds (65,536 to 8,388,608 pixels, the processor's defaults).
"""

from __future__ import annotations

import unicodedata
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

DEFAULT_INSTRUCTION = "Represent the user's input."


def _without_rope_deltas(module: torch.nn.Module) -> None:
    """Make every forward of `module` start without cached rotary position offsets. The forward method itself is
    wrapped: Sentence Transformers calls `model.forward(...)`, which bypasses forward hooks."""
    forward = module.forward

    def wrapped(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401 -- the wrapped forward's own output
        module.rope_deltas = None
        return forward(*args, **kwargs)

    module.forward = wrapped


class OpenEmbedWrapper(InstructSentenceTransformerModel):
    """Sentence Transformers with the model's stock modules; the inputs are built here as chat messages."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("model_kwargs", {}).setdefault("dtype", "bfloat16")
        kwargs.setdefault("processor_kwargs", {}).setdefault(
            "use_fast", False
        )  # PIL resizing, as in our evaluation
        super().__init__(model_name, revision=revision, device=device, **kwargs)
        # Before 5.15, transformers keeps the rotary position offsets of the last batch with images and applies them
        # to a following batch without images: harmless (a constant shift), but it fails when the batch sizes do not
        # divide. Every forward starts without them.
        for module in list(self.model.modules()):
            if hasattr(module, "rope_deltas"):
                _without_rope_deltas(module)

    def get_task_instruction(
        self, task_metadata: TaskMetadata, prompt_type: PromptType | None
    ) -> str:
        instruction = (
            super().get_task_instruction(task_metadata, prompt_type)
            or DEFAULT_INSTRUCTION
        ).strip()
        if instruction and not unicodedata.category(instruction[-1]).startswith("P"):
            instruction += "."
        return instruction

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
        instruction = self.get_task_instruction(task_metadata, prompt_type)
        vectors = []
        for batch in inputs:
            texts, images = batch.get("text"), batch.get("image")
            n = len(texts) if texts is not None else len(images)
            messages = []
            for i in range(n):
                text = texts[i] if texts is not None else None
                image = images[i] if images is not None else None
                pictures = (
                    image
                    if isinstance(image, list)
                    else []
                    if image is None
                    else [image]
                )
                content = [
                    {"type": "image", "image": p.convert("RGB")} for p in pictures
                ]
                content.append(
                    {
                        "type": "text",
                        "text": f"{instruction} {text}" if text else instruction,
                    }
                )
                messages.append([{"role": "user", "content": content}])
            vectors.append(
                np.asarray(self.model.encode(messages, **kwargs), dtype=np.float32)
            )
        return np.concatenate(vectors, axis=0)


# MTEB tasks whose training split, or whose source dataset, is in the training data
# (https://huggingface.co/datasets/UCSC-VLAA/OpenEmbed-Data lists every dataset and its source)
OPENEMBED_TRAINING_DATASETS = {
    # text retrieval: MS MARCO, Natural Questions, HotpotQA, FEVER, Quora duplicate questions
    "MSMARCO",
    "NQ",
    "HotpotQA",
    "FEVER",
    "QuoraRetrieval",
    # images: the MMEB-V2 training sets, ImageNet-21k, Country211, InfoSeek, VQAv2, LLaVA-NeXT
    "Imagenet1k",
    "Imagenet1kZeroShot",
    "ImageNet10Clustering",
    "ImageNetDog15Clustering",
    "TinyImageNetClustering",
    "SUN397",
    "SUN397ZeroShot",
    "Country211",
    "Country211ZeroShot",
    "VOC2007.v2",
    "HatefulMemesI2TRetrieval.v2",
    "HatefulMemesT2IRetrieval.v2",
    "MSCOCOI2TRetrieval",
    "MSCOCOT2IRetrieval",
    "VisualNewsI2TRetrieval",
    "VisualNewsT2IRetrieval",
    "CIRRIT2IRetrieval",
    "FashionIQIT2IRetrieval",
    "NIGHTSI2IRetrieval",
    "OVENIT2ITRetrieval",
    "OVENIT2TRetrieval",
    "EDIST2ITRetrieval",
    "WebQAT2ITRetrieval",
    "WebQAT2TRetrieval",
    "InfoSeekIT2ITRetrieval",
    "InfoSeekIT2TRetrieval",
    "OKVQAIT2TRetrieval",
    "VQA2IT2TRetrieval",
    "VizWizIT2TRetrieval",
    "LLaVAIT2TRetrieval",
    # visual documents: the ColPali, VisRAG, and VDR training sets, DocVQA, InfographicsVQA, ChartQA
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreArxivQARetrieval",
    "VidoreTatdqaRetrieval",
    "VisRAGRetArxivQA",
    "VisRAGRetChartQA",
    "VisRAGRetInfoVQA",
    "VisRAGRetMPDocVQA",
    "VisRAGRetPlotQA",
    "VisRAGRetSlideVQA",
    "JinaVDRDocVQARetrieval",
    "JinaVDRInfovqaRetrieval",
    "JinaVDRArxivQARetrieval",
    "JinaVDRChartQARetrieval",
    "JinaVDRPlotQARetrieval",
    "JinaVDRArabicChartQARetrieval",
    "JinaVDRArabicInfographicsVQARetrieval",
    "VDRMultilingualRetrieval",
}

OPENEMBED_CITATION = """@article{liu2026openembed,
  title   = {{OpenEmbed}: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights},
  author  = {Liu, Yanqing and Zhang, Letian and Yao, Huaxiu and Zheng, Zeyu and Zhou, Yuyin and Xie, Cihang},
  journal = {arXiv preprint arXiv:2612.02432},
  year    = {2026}
}"""

_COMMON: dict[str, Any] = dict(
    loader=OpenEmbedWrapper,
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    release_date="2026-12-01",
    modalities=["image", "text"],
    license="cc-by-nc-4.0",
    max_tokens=262144,
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    public_training_code="https://github.com/UCSC-VLAA/OpenEmbed",
    public_training_data="https://huggingface.co/datasets/UCSC-VLAA/OpenEmbed-Data",
    training_datasets=OPENEMBED_TRAINING_DATASETS,
    citation=OPENEMBED_CITATION,
    extra_requirements_groups=["multimodal-sbert"],
    output_dtypes=OutputDType.BF16,
)


def _meta(size: str, revision: str, n_parameters: int, embed_dim: int) -> ModelMeta:
    return ModelMeta(
        name=f"UCSC-VLAA/OpenEmbed-{size}",
        revision=revision,
        adapted_from=f"Qwen/Qwen3.5-{size}-Base",
        n_parameters=n_parameters,
        n_embedding_parameters=248_320
        * embed_dim,  # the token embedding (vocabulary x hidden size)
        memory_usage_mb=round(
            n_parameters * 4 / 2**20
        ),  # mteb's estimate: four bytes per parameter
        embed_dim=embed_dim,
        reference=f"https://huggingface.co/UCSC-VLAA/OpenEmbed-{size}",
        **_COMMON,
    )


openembed_0p8b = _meta(
    "0.8B", "703b111c5b523adf9f43e55ec7581cd0640619be", 852_985_920, 1024
)
openembed_2b = _meta(
    "2B", "8a4e74b6fde8a888a254f7918c6a65ee1e1bc236", 2_213_241_664, 2048
)
openembed_4b = _meta(
    "4B", "9c903f62d1350091f8c9edc55fe838be9be61e25", 4_539_265_536, 2560
)
openembed_9b = _meta(
    "9B", "a079bdc27ef73b2998bcd9550f4cf49219dd4781", 8_392_695_024, 4096
)
