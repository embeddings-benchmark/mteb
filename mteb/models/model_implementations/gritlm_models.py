from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction

from .e5_instruct import E5_MISTRAL_TRAINING_DATA

if TYPE_CHECKING:
    from mteb.types import PromptType

logger = logging.getLogger(__name__)

GRIT_LM_TRAINING_DATA = E5_MISTRAL_TRAINING_DATA
# source https://arxiv.org/pdf/2402.09906
# Note that some models in their ablations also use MEDI2 but not the main GritLM-7B & GritLM-8x7B models


def gritlm_instruction(
    instruction: str = "", prompt_type: PromptType | None = None
) -> str:
    return (
        "<|user|>\n" + instruction + "\n<|embed|>\n" if instruction else "<|embed|>\n"
    )


class GritLMWrapper(InstructSentenceTransformerModel):
    """GritLM in its embedding mode: bidirectional attention and normalized mean pooling.

    The checkpoints ship no sentence-transformers config, so a plain load builds
    the model's generative mode instead: causal attention and last-token pooling.
    The reference implementation embeds with ``is_causal=False`` and mean-pools
    the tokens after the instruction:
    https://github.com/ContextualAI/gritlm/blob/main/gritlm/gritlm.py
    """

    def __init__(self, model_name: str, revision: str, **kwargs: Any) -> None:
        from sentence_transformers.models import Normalize, Pooling

        # GritLM embeds plain text. Without chat_template=None, sentence-transformers>=5.4
        # renders it through the tokenizer's chat template, with the instruction as a
        # system message that the GritLM template drops.
        kwargs.setdefault("tokenizer_kwargs", {})["chat_template"] = None
        super().__init__(model_name, revision, **kwargs)
        backbone = self.model[0].auto_model
        # transformers>=5.2 applies this to every attention backend, padded
        # batches included.
        backbone.config.is_causal = False
        self.model[1] = Pooling(
            backbone.config.hidden_size,
            pooling_mode="mean",
            include_prompt=False,
        )
        # the reference implementation returns normalized embeddings
        self.model.append(Normalize())


GRITLM_CITATION = """
@misc{muennighoff_generative_2024,
      title={Generative Representational Instruction Tuning},
      author={Niklas Muennighoff and Hongjin Su and Liang Wang and Nan Yang and Furu Wei and Tao Yu and Amanpreet Singh and Douwe Kiela},
      year={2024},
      eprint={2402.09906},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
"""


gritlm7b = ModelMeta(
    loader=GritLMWrapper,
    loader_kwargs=dict(
        instruction_template=gritlm_instruction,
        model_kwargs={"dtype": "auto"},
        # the reference implementation truncates at 512 tokens
        max_seq_length=512,
    ),
    name="GritLM/GritLM-7B",
    model_type=["dense"],
    languages=["eng-Latn", "fra-Latn", "deu-Latn", "ita-Latn", "spa-Latn"],
    open_weights=True,
    revision="13f00a0e36500c80ce12870ea513846a066004af",
    release_date="2024-02-15",
    n_parameters=7_240_000_000,
    n_embedding_parameters=131_072_000,
    memory_usage_mb=13813,
    embed_dim=4096,
    license="apache-2.0",
    # transformers>=5.2 honours `config.is_causal=False`; sentence-transformers<6
    # strips the instruction's trailing newline when counting its tokens
    extra_requirements_groups=["sentence-transformers>=6.0.0", "transformers>=5.2.0"],
    max_tokens=32768,
    reference="https://huggingface.co/GritLM/GritLM-7B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["GritLM", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    training_datasets=GRIT_LM_TRAINING_DATA,
    # section 3.1 "We finetune our final models from Mistral 7B [68] and Mixtral 8x7B [69] using adaptations of E5 [160] and the Tülu 2 data
    public_training_code="https://github.com/ContextualAI/gritlm",
    public_training_data=None,
    citation=GRITLM_CITATION,
)

gritlm8x7b = ModelMeta(
    loader=GritLMWrapper,
    loader_kwargs=dict(
        instruction_template=gritlm_instruction,
        model_kwargs={"dtype": "auto"},
        # the reference implementation truncates at 512 tokens
        max_seq_length=512,
    ),
    name="GritLM/GritLM-8x7B",
    model_type=["dense"],
    languages=["eng-Latn", "fra-Latn", "deu-Latn", "ita-Latn", "spa-Latn"],
    open_weights=True,
    revision="7f089b13e3345510281733ca1e6ff871b5b4bc76",
    release_date="2024-02-15",
    n_parameters=57_920_000_000,
    n_embedding_parameters=None,
    n_active_parameters_override=13_000_000_000,
    memory_usage_mb=89079,
    embed_dim=4096,
    license="apache-2.0",
    # transformers>=5.2 honours `config.is_causal=False`; sentence-transformers<6
    # strips the instruction's trailing newline when counting its tokens
    extra_requirements_groups=["sentence-transformers>=6.0.0", "transformers>=5.2.0"],
    max_tokens=32768,
    reference="https://huggingface.co/GritLM/GritLM-8x7B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["GritLM", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    training_datasets=GRIT_LM_TRAINING_DATA,
    modalities=["text"],
    citation=GRITLM_CITATION,
    # section 3.1 "We finetune our final models from Mistral 7B [68] and Mixtral 8x7B [69] using adaptations of E5 [160] and the Tülu 2 data
    public_training_code="https://github.com/ContextualAI/gritlm",
    public_training_data=None,
)
