from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType

from .e5_instruct import E5_INSTRUCTION
from .e5_models import ME5_TRAINING_DATA
from .facebookai import XLMR_LANGUAGES

dimyon = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=E5_INSTRUCTION,
        model_kwargs={"dtype": OutputDType.FLOAT32},
        apply_instruction_to_passages=False,
    ),
    name="noamschwartz1/dimyon",
    model_type=["dense"],
    languages=XLMR_LANGUAGES,
    open_weights=True,
    revision="f1de5fea762c7eabac218def1f710685930d5dd2",
    release_date="2026-12-29",
    n_parameters=560_000_000,
    n_embedding_parameters=256_002_048,
    memory_usage_mb=2136,
    embed_dim=1024,
    license="mit",
    max_tokens=512,
    reference="https://huggingface.co/noamschwartz1/dimyon",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    adapted_from="intfloat/multilingual-e5-large-instruct",
    # Fine-tuned on synthetic Hebrew retrieval data (no MTEB task data); the base model's data carries over.
    training_datasets=ME5_TRAINING_DATA,
    output_dtypes=OutputDType.FLOAT32,
)
