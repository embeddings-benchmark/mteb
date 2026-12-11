from __future__ import annotations

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType


def specter3_instruction(
    instruction: str, prompt_type: PromptType | None = None
) -> str:
    # As in the authors' evaluation, symmetric inputs (clustering, STS) and documents get no instruction.
    # https://github.com/allenai/specter3/blob/82dedacfb3ca96840c13c223633bd9b408de78d3/configs/eval/models.yaml#L3
    if not instruction or prompt_type != PromptType.query:
        return ""
    return f"Instruct: {instruction}\nQuery: "


specter3_base = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=specter3_instruction,
    ),
    name="allenai/specter3-base",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="4aee61ee243aa30347927735812b2748cd159b2d",
    release_date="2026-12-04",
    n_parameters=596_049_920,
    n_embedding_parameters=155_582_464,
    memory_usage_mb=1137,
    embed_dim=[256, 512, 1024],
    license="apache-2.0",
    max_tokens=4096,
    reference="https://huggingface.co/allenai/specter3-base",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code="https://github.com/allenai/specter3",
    public_training_data="https://huggingface.co/datasets/allenai/specter-bench",
    training_datasets={"QASPER"},
    adapted_from="microsoft/harrier-oss-v1-0.6b",
    extra_requirements_groups=["transformers-v5"],
)

specter3_small = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=specter3_instruction,
        # Gemma 3 with SDPA attention returns wrong embeddings for some padded batches
        # https://github.com/allenai/specter3/blob/8a93b001c002d4026c0ceb97fd3cbf9c547307e5/configs/eval/models.yaml#L14
        model_kwargs={"attn_implementation": "eager"},
    ),
    name="allenai/specter3-small",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="8a5075f072373099637dddf69e66e4d9c1ab5e16",
    release_date="2026-12-04",
    n_parameters=268_098_176,
    n_embedding_parameters=167_772_160,
    memory_usage_mb=511,
    embed_dim=[256, 512, 640],
    license="apache-2.0",
    max_tokens=4096,
    reference="https://huggingface.co/allenai/specter3-small",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code="https://github.com/allenai/specter3",
    public_training_data="https://huggingface.co/datasets/allenai/specter-bench",
    training_datasets={"QASPER"},
    adapted_from="microsoft/harrier-oss-v1-270m",
    extra_requirements_groups=["transformers-v5"],
)

specter3_large = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=specter3_instruction,
    ),
    name="allenai/specter3-large",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="e148273569bf2a7ef471c5d2281985b51a19ac56",
    release_date="2026-12-04",
    n_parameters=4_021_774_336,
    n_embedding_parameters=388_262_400,
    memory_usage_mb=7671,
    embed_dim=[256, 512, 1024, 2560],
    license="apache-2.0",
    max_tokens=4096,
    reference="https://huggingface.co/allenai/specter3-large",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code="https://github.com/allenai/specter3",
    public_training_data="https://huggingface.co/datasets/allenai/specter-bench",
    training_datasets={"QASPER"},
    adapted_from="Octen/Octen-Embedding-4B",
    extra_requirements_groups=["transformers-v5"],
)
