"""ColMinistral3 (Omundu): late-interaction visual document retriever built on Ministral 3.

The Hub repositories are sentence-transformers ``MultiVectorEncoder`` checkpoints with remote model and processor
code: pages are encoded as [image] + "Describe the image." and queries get 10 "</s>" appended (query
augmentation), both through the repository's sentence_transformers chat template, as in training.
"""

from __future__ import annotations

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import MultiVectorWrapper
from mteb.types import OutputDType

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
    loader=MultiVectorWrapper,
    # vision tower, projector and head stay fp32 (model code); flash attention keeps the vision tower memory linear
    # in the number of pages of a batch
    loader_kwargs=dict(
        trust_remote_code=True,
        model_kwargs={"dtype": "bfloat16", "attn_implementation": "flash_attention_2"},
    ),
    model_type=["late-interaction"],
    modalities=["image", "text"],
    languages=COLMINISTRAL3_LANGUAGES,
    release_date="2026-12-09",
    max_tokens=256,  # queries are truncated to 256 tokens
    embed_dim=320,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/omundu-ai/colministral3-v1",
    public_training_data="https://huggingface.co/datasets/Omundu/colministral3-train-v1",
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    similarity_fn_name=ScoringFunction.MAX_SIM,
    use_instructions=True,  # fixed page prompt "Describe the image." and 10 "</s>" appended to queries
    training_datasets=COLMINISTRAL3_TRAINING_DATA,
    output_dtypes=OutputDType.FLOAT32,  # embeddings come out in fp32 (fp32 head; checked)
    extra_requirements_groups=[
        "image",
        "flash-attn>=2.6.3",
        "transformers>=5",
        "sentence-transformers>=6",
    ],
)

colministral3_3b = ModelMeta(
    name="Omundu/colministral3-3b-v1",
    revision="c3d1240e292069173f882eb469a3d321df936d20",
    n_parameters=3_850_073_408,
    n_embedding_parameters=402_653_184,  # 131,072 x 3,072
    memory_usage_mb=8147,  # language model bf16 + vision tower, projector and head fp32
    adapted_from="mistralai/Ministral-3-3B-Instruct-2512",
    reference="https://huggingface.co/Omundu/colministral3-3b-v1",
    **_COMMON,
)

colministral3_8b = ModelMeta(
    name="Omundu/colministral3-8b-v1",
    revision="ef7deb5e0d7b3373c228ad5e136dade395bb6198",
    n_parameters=8_382_466_368,  # without the language-modelling head of Ministral 3 (unused)
    n_embedding_parameters=536_870_912,  # 131,072 x 4,096
    memory_usage_mb=16808,  # language model bf16 + vision tower, projector and head fp32
    adapted_from="mistralai/Ministral-3-8B-Instruct-2512",
    reference="https://huggingface.co/Omundu/colministral3-8b-v1",
    **_COMMON,
)
