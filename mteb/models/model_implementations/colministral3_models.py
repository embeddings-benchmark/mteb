"""ColMinistral3 (Omundu): late-interaction visual document retriever built on Ministral 3.

The Hub repositories use the standard transformers layout with remote code (configuration_colministral3.py,
modeling_colministral3.py, processing_colministral3.py), loaded with AutoModel / AutoProcessor.
"""

from __future__ import annotations

import importlib.util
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
    tokens); queries: text + 10 "</s>". The model code keeps the vision tower, projector and head in fp32 and runs
    the forward under bf16 autocast, as in training."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        attn_implementation: str | None = None,
        **kwargs: Any,
    ):
        import torch
        from transformers import AutoModel, AutoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if attn_implementation is None:
            # with sdpa the vision tower attends over all the pages of a batch at once (memory grows quadratically)
            attn_implementation = (
                "flash_attention_2"
                if str(self.device).startswith("cuda")
                and importlib.util.find_spec("flash_attn") is not None
                else "sdpa"
            )
        self.model = AutoModel.from_pretrained(
            model_name,
            revision=revision,
            dtype=torch.bfloat16,
            attn_implementation=attn_implementation,
            trust_remote_code=True,
            **kwargs,
        ).to(self.device)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
        )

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
        with torch.no_grad():
            for batch in tqdm(
                inputs,
                disable=not kwargs.get("show_progress_bar", True),
                desc="Encoding",
            ):
                if has_image:
                    images = [
                        b if isinstance(b, Image.Image) else F.to_pil_image(b)
                        for b in batch["image"]
                    ]
                    processed = self.processor.process_images(images)
                else:
                    processed = self.processor.process_queries(batch["text"])
                out = self.model(**processed.to(self.device)).embeddings
                embeddings.extend(
                    o.cpu() for o in out
                )  # zero vectors at padding positions
        return torch.nn.utils.rnn.pad_sequence(
            embeddings, batch_first=True, padding_value=0
        )

    def similarity(self, a: Array, b: Array) -> Array:
        return self.processor.score_multi_vector(a, b, device=self.device)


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
    extra_requirements_groups=["transformers-v5"],
)

colministral3_3b = ModelMeta(
    name="Omundu/colministral3-3b-v1",
    revision="f6b32f4fb36325ea010ece651059a2c4a1e6ed30",
    n_parameters=3_850_073_408,
    n_embedding_parameters=402_653_184,  # 131,072 x 3,072
    memory_usage_mb=8147,  # language model bf16 + vision tower, projector and head fp32
    adapted_from="mistralai/Ministral-3-3B-Instruct-2512",
    reference="https://huggingface.co/Omundu/colministral3-3b-v1",
    **_COMMON,
)

colministral3_8b = ModelMeta(
    name="Omundu/colministral3-8b-v1",
    revision="807b0b3f666a4be47a033533af6ad87ace92426a",
    n_parameters=8_382_466_368,  # without the language-modelling head of Ministral 3 (unused)
    n_embedding_parameters=536_870_912,  # 131,072 x 4,096
    memory_usage_mb=16808,  # language model bf16 + vision tower, projector and head fp32
    adapted_from="mistralai/Ministral-3-8B-Instruct-2512",
    reference="https://huggingface.co/Omundu/colministral3-8b-v1",
    **_COMMON,
)
