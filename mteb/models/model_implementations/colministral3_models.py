"""ColMinistral3 (Omundu): late-interaction visual document retriever built on Ministral 3.

The model and processor code lives in the Hugging Face repositories (trust_remote_code: modeling_colministral3.py and
processing_colministral3.py). The inference package github.com/omundu-ai/colministral3-v1 is not used: it installs as
`colpali_engine`, the import name of the official colpali-engine used by other mteb models.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType


class ColMinistral3Wrapper(AbsEncoder):
    """Late interaction (one 320-d vector per token, MaxSim). Pages: [image] + "Describe the image." (<= 1,572 visual
    tokens); queries: text + 10 "</s>". Base in bf16 + unmerged DoRA adapters, trained modules in fp32, bf16 autocast:
    the precision is fixed by the model code."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        **kwargs: Any,
    ):
        from pathlib import Path

        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModel, AutoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # Local copy first: given a Hub id, AutoModel sees adapter_config.json, takes the repository for a PEFT adapter
        # and looks for the base model named in it ("base", a subfolder of the same repository) on the Hub.
        path = (
            model_name
            if Path(model_name).is_dir()
            else snapshot_download(model_name, revision=revision)
        )
        self.model = AutoModel.from_pretrained(
            path, trust_remote_code=True, device=self.device, **kwargs
        )
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)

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
        import torch
        import torchvision.transforms.functional as F
        from PIL import Image

        features = inputs.dataset.features
        has_image, has_text = "image" in features, "text" in features
        if has_image == has_text:
            raise ValueError(
                "ColMinistral3 encodes either page images or text queries, not both or neither."
            )
        embeddings: list[torch.Tensor] = []
        for batch in tqdm(
            inputs, disable=not kwargs.get("show_progress_bar", True), desc="Encoding"
        ):
            if has_image:
                images = [
                    b if isinstance(b, Image.Image) else F.to_pil_image(b)
                    for b in batch["image"]
                ]
                processed = self.processor.process_images(images)
            else:
                processed = self.processor.process_queries(batch["text"])
            out = self.model.encode(processed)
            embeddings.extend(o.cpu() for o in out)  # zero vectors at padding positions
        return torch.nn.utils.rnn.pad_sequence(
            embeddings, batch_first=True, padding_value=0
        )

    def similarity(self, a: Array, b: Array) -> Array:
        return self.processor.score(a, b, device=self.device)


# Main languages of the training queries (lang column of the 2.1 M training pairs): eng 1.04 M, fra 377 k,
# spa / deu / ita ~221 k each (98.9 % of the pairs). 19 other EU languages appear with ~1.2 k pairs each and are not listed.
COLMINISTRAL3_LANGUAGES = ["eng-Latn", "fra-Latn", "spa-Latn", "deu-Latn", "ita-Latn"]

# MTEB tasks whose training split, or whose source dataset, is in the training data, then the other training sets.
COLMINISTRAL3_TRAINING_DATA = {
    # vidore/colpali_train_set, vidore/colpali-train-set-splitted-translated, vidore/tatdqa_train
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreTatdqaRetrieval",
    "VidoreArxivQARetrieval",
    # Metric-AI/tabfquad_train_set
    "VidoreTabfquadRetrieval",
    # llamaindex/vdr-multilingual-train, vidore/li-vdr-translated
    "VDRMultilingualRetrieval",
    # openbmb/VisRAG-Ret-Train-In-domain-data, AHS-uni/mpdocvqa-qa, AHS-uni/slidevqa-qa
    "VisRAGRetArxivQA",
    "VisRAGRetChartQA",
    "VisRAGRetInfoVQA",
    "VisRAGRetMPDocVQA",
    "VisRAGRetPlotQA",
    "VisRAGRetSlideVQA",
    # ChartQA and PlotQA training splits (via VisRAG-Ret-Train-In-domain-data): same source datasets
    "JinaVDRChartQARetrieval",
    "JinaVDRPlotQARetrieval",
    "JinaVDRTableVQARetrieval",
    # ibm-research/REAL-MM-RAG_FinTabTrainSet (+ _rephrased), declared as by IBM for its own models
    "RealMMRAGFinReportRetrieval",
    # training sets without an mteb task
    "openbmb/VisRAG-Ret-Train-Synthetic-data",
    "NTT-hil-insight/OpenDocVQA",
    "AHS-uni/dude-qa",
    "cmarkea/doc-vqa",
    "DocReRank/FinHNQue-FinanceHardNegativeQueries",
    "racineai/VDR_Geotechnie",
    "racineai/VDR_Hydrogen",
    "racineai/VDR_Nato",
    "racineai/VDR_Nuclear",
    "racineai/VDR_Renewable_Regulation",
    "vidore/vdsid_french",
    "lbourdois/VQA-Marsouuu-central-banks-and-monetary-authorities-reports-clean",
}

_COMMON = dict(
    loader=ColMinistral3Wrapper,
    model_type=["late-interaction"],
    modalities=["image", "text"],
    languages=COLMINISTRAL3_LANGUAGES,
    release_date="2026-12-09",
    max_tokens=256,  # text inputs are truncated to 256 tokens
    embed_dim=320,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/omundu-ai/colministral3-v1",
    public_training_data="https://huggingface.co/datasets/Omundu/colministral3-train-v1",
    framework=["PyTorch", "Transformers", "safetensors"],
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=True,  # fixed page prompt "Describe the image." and 10 "</s>" appended to queries
    training_datasets=COLMINISTRAL3_TRAINING_DATA,
    output_dtypes=OutputDType.FLOAT32,  # embeddings come out in fp32 (fp32 head; checked)
    extra_requirements_groups=["peft", "transformers-v5"],
)

colministral3_3b = ModelMeta(
    name="Omundu/colministral3-3b-v1",
    revision="415daa8657ad6896ef6e4c135b33a3efd435ad6f",
    n_parameters=3_900_286_274,  # used at inference (without the unused copies of modules_to_save)
    n_embedding_parameters=402_653_184,  # 131,072 x 3,072
    memory_usage_mb=9141,  # weights as loaded: base bf16 + trained modules fp32
    adapted_from="mistralai/Ministral-3-3B-Instruct-2512",
    reference="https://huggingface.co/Omundu/colministral3-3b-v1",
    **_COMMON,
)

colministral3_8b = ModelMeta(
    name="Omundu/colministral3-8b-v1",
    revision="d0752676f0d6bf3ffd32149879d6ae89ab4b8471",
    n_parameters=9_009_928_514,  # used at inference (without the unused copies of modules_to_save)
    n_embedding_parameters=536_870_912,  # 131,072 x 4,096
    memory_usage_mb=18995,  # weights as loaded: base bf16 + trained modules fp32
    adapted_from="mistralai/Ministral-3-8B-Instruct-2512",
    reference="https://huggingface.co/Omundu/colministral3-8b-v1",
    **_COMMON,
)
