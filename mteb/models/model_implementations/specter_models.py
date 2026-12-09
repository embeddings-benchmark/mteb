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
