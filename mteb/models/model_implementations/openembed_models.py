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
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

DEFAULT_INSTRUCTION = "Represent the user's input."


class OpenEmbedWrapper(InstructSentenceTransformerModel):
    """Sentence Transformers with the model's stock modules; the inputs are built here as chat messages."""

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

OPENEMBED_CITATION = """@article{liu_openembed_2026,
  title   = {{OpenEmbed}: A Family of Frontier Multimodal Embedding Models with Open Data, Code, and Weights},
  author  = {Liu, Yanqing and Zhang, Letian and Yao, Huaxiu and Zheng, Zeyu and Zhou, Yuyin and Xie, Cihang},
  journal = {arXiv preprint arXiv:2612.02432},
  year    = {2026},
  doi     = {10.48550/arXiv.2612.02432}
}"""

# n_embedding_parameters: the token embedding (248,320 tokens x hidden size); memory_usage_mb: four bytes per parameter.
# The slow image processor resizes with PIL, as in our evaluation.
openembed_0p8b = ModelMeta(
    loader=OpenEmbedWrapper,
    loader_kwargs=dict(
        model_kwargs={"dtype": "bfloat16"},
        processor_kwargs={"use_fast": False},
    ),
    name="UCSC-VLAA/OpenEmbed-0.8B",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="703b111c5b523adf9f43e55ec7581cd0640619be",
    release_date="2026-12-01",
    modalities=["image", "text"],
    n_parameters=852_985_920,
    n_embedding_parameters=254_279_680,
    memory_usage_mb=3254,
    embed_dim=1024,
    license="cc-by-nc-4.0",
    max_tokens=262144,
    reference="https://huggingface.co/UCSC-VLAA/OpenEmbed-0.8B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    adapted_from="Qwen/Qwen3.5-0.8B-Base",
    public_training_code="https://github.com/UCSC-VLAA/OpenEmbed",
    public_training_data="https://huggingface.co/datasets/UCSC-VLAA/OpenEmbed-Data",
    training_datasets=OPENEMBED_TRAINING_DATASETS,
    citation=OPENEMBED_CITATION,
    output_dtypes=OutputDType.BF16,
    # transformers<5.15 carries rotary offsets from an image batch into the next text-only batch
    extra_requirements_groups=["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
)

openembed_2b = ModelMeta(
    loader=OpenEmbedWrapper,
    loader_kwargs=dict(
        model_kwargs={"dtype": "bfloat16"},
        processor_kwargs={"use_fast": False},
    ),
    name="UCSC-VLAA/OpenEmbed-2B",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="8a4e74b6fde8a888a254f7918c6a65ee1e1bc236",
    release_date="2026-12-01",
    modalities=["image", "text"],
    n_parameters=2_213_241_664,
    n_embedding_parameters=508_559_360,
    memory_usage_mb=8443,
    embed_dim=2048,
    license="cc-by-nc-4.0",
    max_tokens=262144,
    reference="https://huggingface.co/UCSC-VLAA/OpenEmbed-2B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    adapted_from="Qwen/Qwen3.5-2B-Base",
    public_training_code="https://github.com/UCSC-VLAA/OpenEmbed",
    public_training_data="https://huggingface.co/datasets/UCSC-VLAA/OpenEmbed-Data",
    training_datasets=OPENEMBED_TRAINING_DATASETS,
    citation=OPENEMBED_CITATION,
    output_dtypes=OutputDType.BF16,
    extra_requirements_groups=["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
)

openembed_4b = ModelMeta(
    loader=OpenEmbedWrapper,
    loader_kwargs=dict(
        model_kwargs={"dtype": "bfloat16"},
        processor_kwargs={"use_fast": False},
    ),
    name="UCSC-VLAA/OpenEmbed-4B",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="9c903f62d1350091f8c9edc55fe838be9be61e25",
    release_date="2026-12-01",
    modalities=["image", "text"],
    n_parameters=4_539_265_536,
    n_embedding_parameters=635_699_200,
    memory_usage_mb=17316,
    embed_dim=2560,
    license="cc-by-nc-4.0",
    max_tokens=262144,
    reference="https://huggingface.co/UCSC-VLAA/OpenEmbed-4B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    adapted_from="Qwen/Qwen3.5-4B-Base",
    public_training_code="https://github.com/UCSC-VLAA/OpenEmbed",
    public_training_data="https://huggingface.co/datasets/UCSC-VLAA/OpenEmbed-Data",
    training_datasets=OPENEMBED_TRAINING_DATASETS,
    citation=OPENEMBED_CITATION,
    output_dtypes=OutputDType.BF16,
    extra_requirements_groups=["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
)

openembed_9b = ModelMeta(
    loader=OpenEmbedWrapper,
    loader_kwargs=dict(
        model_kwargs={"dtype": "bfloat16"},
        processor_kwargs={"use_fast": False},
    ),
    name="UCSC-VLAA/OpenEmbed-9B",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="a079bdc27ef73b2998bcd9550f4cf49219dd4781",
    release_date="2026-12-01",
    modalities=["image", "text"],
    n_parameters=8_392_695_024,
    n_embedding_parameters=1_017_118_720,
    memory_usage_mb=32016,
    embed_dim=4096,
    license="cc-by-nc-4.0",
    max_tokens=262144,
    reference="https://huggingface.co/UCSC-VLAA/OpenEmbed-9B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    adapted_from="Qwen/Qwen3.5-9B-Base",
    public_training_code="https://github.com/UCSC-VLAA/OpenEmbed",
    public_training_data="https://huggingface.co/datasets/UCSC-VLAA/OpenEmbed-Data",
    training_datasets=OPENEMBED_TRAINING_DATASETS,
    citation=OPENEMBED_CITATION,
    output_dtypes=OutputDType.BF16,
    extra_requirements_groups=["sentence-transformers>=5.7.0", "transformers>=5.15.0"],
)
