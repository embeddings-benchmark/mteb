"""Axiomorph Research compact English text embedding models."""

from __future__ import annotations

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.types import OutputDType

from .arctic_models import arctic_v1_training_datasets
from .bge_models import bge_training_data
from .google_embeddinggemma import (
    GECKO_TRAINING_DATA,
    MULTILINGUAL_EVALUATED_LANGUAGES,
    EmbeddingGemma2Wrapper,
)
from .harrier_models import (
    harrier_task_prompts,
    harrier_training_data,
    instruction_template,
)
from .opensearch_neural_embed_models import (
    instruction_template as opensearch_instruction_template,
)
from .opensearch_neural_embed_models import (
    opensearch_neural_embed_v1_training_data,
    opensearch_task_prompts,
)
from .qwen3_models import (
    multilingual_langs as qwen3_multilingual_langs,
)
from .qwen3_models import (
    q3e_instruct_loader,
)
from .qwen3_models import (
    training_data as qwen3_training_data,
)

AXIOMORPH_QUERY_PROMPTS = {
    "query": "Represent this sentence for searching relevant passages: ",
}

axiomorph_bge_base_99m_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"model_prompts": AXIOMORPH_QUERY_PROMPTS},
    name="axiomorph-research/Axiomorph-BGE-Base-99M-v1",
    model_type=["dense"],
    revision="5673503ea1741452bae3de472b937646e7d1df1c",
    release_date="2026-12-14",
    languages=["eng-Latn"],
    n_parameters=99_153_600,
    n_embedding_parameters=23_440_896,
    memory_usage_mb=378,
    max_tokens=512,
    embed_dim=768,
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    reference="https://huggingface.co/axiomorph-research/Axiomorph-BGE-Base-99M-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=bge_training_data,
    adapted_from="BAAI/bge-base-en-v1.5",
    superseded_by=None,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    citation=None,
    contacts=["dmelcher5151"],
)

axiomorph_arctic_embed_99m_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"model_prompts": AXIOMORPH_QUERY_PROMPTS},
    name="axiomorph-research/Axiomorph-Arctic-Embed-99M-v1",
    model_type=["dense"],
    revision="3d61293724b1691f12f060458a55c18f048b5b8e",
    release_date="2026-12-14",
    languages=["eng-Latn"],
    n_parameters=99_153_600,
    n_embedding_parameters=23_440_896,
    memory_usage_mb=378,
    max_tokens=512,
    embed_dim=768,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    reference="https://huggingface.co/axiomorph-research/Axiomorph-Arctic-Embed-99M-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=arctic_v1_training_datasets,
    adapted_from="Snowflake/snowflake-arctic-embed-m-v1.5",
    superseded_by=None,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    citation=None,
    contacts=["dmelcher5151"],
)

axiomorph_harrier_250m_v1 = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs={
        "instruction_template": instruction_template,
        "apply_instruction_to_passages": False,
        "prompts_dict": harrier_task_prompts,
    },
    name="axiomorph-research/Axiomorph-Harrier-250M-v1",
    model_type=["dense"],
    revision="c1fad814015a63ffc9df3a0b22d4ea872d3ab456",
    release_date="2026-12-15",
    languages=["eng-Latn"],
    n_parameters=249_850_496,
    n_embedding_parameters=167_772_160,
    memory_usage_mb=477,
    max_tokens=32768,
    embed_dim=640,
    license="mit",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    reference="https://huggingface.co/axiomorph-research/Axiomorph-Harrier-250M-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=harrier_training_data,
    adapted_from="microsoft/harrier-oss-v1-270m",
    superseded_by=None,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    citation=None,
    contacts=["dmelcher5151"],
)

axiomorph_embeddinggemma2_99m_v1 = ModelMeta(
    loader=EmbeddingGemma2Wrapper,  # type: ignore[call-arg]
    name="axiomorph-research/Axiomorph-EmbeddingGemma2-99M-v1",
    model_type=["dense"],
    revision="be112168ac34626094bce91236f63f6e086df7f1",
    release_date="2026-12-17",
    languages=MULTILINGUAL_EVALUATED_LANGUAGES,
    n_parameters=233_253_632,
    n_embedding_parameters=134_217_728,
    memory_usage_mb=890,
    max_tokens=8192,
    embed_dim=[768, 512, 256, 128],
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    reference="https://huggingface.co/axiomorph-research/Axiomorph-EmbeddingGemma2-99M-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=GECKO_TRAINING_DATA,
    adapted_from="google/embeddinggemma-2",
    superseded_by=None,
    modalities=["text", "image", "audio", "video"],
    output_dtypes=OutputDType.FLOAT32,
    citation=None,
    extra_requirements_groups=["transformers>=4.56.0"],
    contacts=["dmelcher5151"],
)
axiomorph_opensearch_embed_499m_v1 = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs={
        "instruction_template": opensearch_instruction_template,
        "apply_instruction_to_passages": True,
        "prompts_dict": opensearch_task_prompts,
        "max_seq_length": 8192,
        "model_kwargs": {"torch_dtype": "bfloat16"},
    },
    name="axiomorph-research/Axiomorph-OpenSearch-Embed-499M-v1",
    model_type=["dense"],
    revision="9d1efe65cd83d6a562f425b4747e1cb9b5283974",
    release_date="2026-12-18",
    languages=["eng-Latn"],
    n_parameters=498_785_280,
    n_embedding_parameters=155_309_056,
    memory_usage_mb=951,
    max_tokens=8192,
    embed_dim=2048,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    reference="https://huggingface.co/axiomorph-research/Axiomorph-OpenSearch-Embed-499M-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=opensearch_neural_embed_v1_training_data,
    adapted_from="opensearch-project/opensearch-neural-embed-v1",
    superseded_by=None,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    citation=None,
    contacts=["dmelcher5151"],
)
axiomorph_qwen3_embedding_8b_v1 = ModelMeta(
    loader=q3e_instruct_loader,
    name="axiomorph-research/Axiomorph-Qwen3-Embedding-8B-v1",
    model_type=["dense"],
    revision="a46e582f2db12f71818717684b4e8f75533aff08",
    release_date="2026-12-20",
    languages=qwen3_multilingual_langs,
    n_parameters=7_567_295_488,
    n_embedding_parameters=621_219_840,
    memory_usage_mb=14433,
    max_tokens=32768,
    embed_dim=4096,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    reference="https://huggingface.co/axiomorph-research/Axiomorph-Qwen3-Embedding-8B-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=qwen3_training_data,
    adapted_from="Qwen/Qwen3-Embedding-8B",
    superseded_by=None,
    modalities=["text"],
    output_dtypes=OutputDType.FLOAT32,
    citation=None,
    contacts=["dmelcher5151"],
)
