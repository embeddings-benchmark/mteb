from __future__ import annotations

import logging
import warnings
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Literal, cast, get_args, overload

from mteb._helpful_enum import HelpfulStrEnum
from mteb.abstasks.task_metadata import TaskType
from mteb.similarity_functions import (
    _upcast_low_precision,
    cos_sim,
    pairwise_cos_sim,
    select_pairwise_similarity,
    select_similarity,
)
from mteb.types import (
    PromptType,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import (
        Array,
        BatchedInput,
        EncodeKwargs,
    )

    from .model_meta import ModelMeta

logger = logging.getLogger(__name__)

# Smaller versions of slow tasks use the prompts that models define for the full task.
# `adapted_from` is not used for this: it also lists translations and other rewrites, and
# following it would change the scores of existing tasks.
_SMALLER_VERSION_OF = {
    "CIRRIT2IHardNegatives": "CIRRIT2IRetrieval",
    "CommonVoiceMicro21T2ARetrieval": "CommonVoiceMini21T2ARetrieval",
    "CovidRetrievalHardNegatives": "CovidRetrieval",
    "TRECCOVIDHardNegatives": "TRECCOVID",
    "VisualNewsI2THardNegatives": "VisualNewsI2TRetrieval",
}


def get_prompt_task_name(task_name: str) -> str:
    """Get the task name under which models define their prompt for a task."""
    return _SMALLER_VERSION_OF.get(task_name, task_name)


class PromptSource(HelpfulStrEnum):
    """Source of an instruction used by `AbsEncoder.get_instruction`.

    Attributes:
        CUSTOM_PROMPT: `prompts_dict[task_name]` defined in the model implementation.
        DEFAULT_TASK_PROMPT: The `prompt` defined in the task metadata.
        TASK_TYPE_PROMPT: `prompts_dict[task_type]` defined in the model implementation.
        ENCODE_TYPE_PROMPT: `prompts_dict[prompt_type]` (e.g. `"query"`) defined in the model implementation.
    """

    CUSTOM_PROMPT = "custom_prompt"
    DEFAULT_TASK_PROMPT = "default_task_prompt"
    TASK_TYPE_PROMPT = "task_type_prompt"
    ENCODE_TYPE_PROMPT = "encode_type_prompt"


class AbsEncoder(ABC):
    """Base class to indicate that this is a wrapper for a model.

    Also contains some utility functions for wrappers for working with prompts and instructions.

    Attributes:
        model: The model to be wrapped.
        mteb_model_meta: Metadata about the model.
        model_prompts: A dictionary of prompts to be used for encoding sentences.
        instruction_template: A template for formatting instructions. Can be a string with '{instruction}' or
            a callable that takes the instruction and prompt type and returns a formatted instruction.
        prompts_dict: A dictionary of prompts to be used for encoding sentences, overrides model_prompts if provided.
        prompt_priority: The order in which instruction sources are checked by `get_instruction`, the first
            available one is used. See `PromptSource` for the available sources.
    """

    model: Any
    mteb_model_meta: ModelMeta | None = None
    model_prompts: dict[str, str] | None = None
    instruction_template: str | Callable[[str, PromptType | None], str] | None = None
    prompts_dict: dict[str, str] | None = None
    prompt_priority: Sequence[PromptSource] = (
        PromptSource.CUSTOM_PROMPT,
        PromptSource.TASK_TYPE_PROMPT,
        PromptSource.ENCODE_TYPE_PROMPT,
        PromptSource.DEFAULT_TASK_PROMPT,
    )

    def get_prompt_name(
        self,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None,
    ) -> str | None:
        """A wrapper function around the model.encode method that handles the prompt_name argument and standardizes the output to a numpy array.

        The order of priorities for prompt selection are:
            1. Composed prompt of task name + prompt type
            2. Specific task prompt
            3. Composed prompt of task type + prompt type
            4. Specific task type prompt
            5. Specific prompt type

        Args:
            task_metadata: The task name to use for building the encoding prompt
            prompt_type: The prompt type (e.g. "query" | "document") to use for building the encoding prompt

        Returns:
            The name of the prompt to use, or None if no prompt is found.
        """
        return get_prompt_name(self.model_prompts, task_metadata, prompt_type)

    def get_prompt(
        self,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None,
    ) -> str | None:
        """Get the prompt to be used for encoding sentences.

        Args:
            task_metadata: The metadata of the task.
            prompt_type: The name type of prompt.
        """
        return get_prompt_name(self.model_prompts, task_metadata, prompt_type)

    @staticmethod
    @overload
    def validate_task_to_prompt_name(
        task_to_prompt: dict[str, str] | None,
        raise_for_invalid_keys: Literal[True] = True,
    ) -> dict[str, str] | None: ...

    @staticmethod
    @overload
    def validate_task_to_prompt_name(
        task_to_prompt: dict[str, str] | None,
        raise_for_invalid_keys: Literal[False] = False,
    ) -> tuple[dict[str, str], Sequence[str]] | tuple[None, None]: ...

    @staticmethod
    def validate_task_to_prompt_name(
        task_to_prompt: dict[str, str] | None,
        raise_for_invalid_keys: bool = True,
    ) -> (
        dict[str, str] | tuple[dict[str, str], Sequence[str]] | tuple[None, None] | None
    ):
        """Validates that the keys in task_to_prompt_name map to a known task or prompt type.

        A key is valid if:

        1.  It is a valid task name; or
        2.  It is a valid task type; or
        3.  It is a valid prompt type; or
        4.  It is a compound key of the form "{task_name}-{prompt_type}" where task_name is a valid task type or task
            name and prompt_type is a valid prompt type.

        See the
        [MTEB docs](https://docs.mteb.org/get_started/usage/running_the_evaluation/#running-sentencetransformer-model-with-prompts)
        for a complete description of the order or precedence for these keys when running an evaluation.

        Arguments:
            task_to_prompt: The dictionary of prompts.
            raise_for_invalid_keys: If True, raise an error when an invalid key is encountered, otherwise return the
                list of error messages along with a filtered dictionary of prompts with valid keys. Defaults to True
                for backward compatibility.

        Returns:
            - None if `task_to_prompt` is None or empty;
            - Only a dictionary of validated prompts if `raise_for_invalid_keys` is `True`; or
            - A tuple containing the filtered dictionary of valid prompts and the set of error messages for the
                invalid prompts `raise_for_invalid` is `False`
        """
        if not task_to_prompt:
            return None if raise_for_invalid_keys else (None, None)

        task_types = get_args(TaskType)
        prompt_types = [e.value for e in PromptType]
        valid_keys_msg = f"Valid keys are task types [{task_types}], prompt types [{prompt_types}], and task names"
        valid_prompt_type_endings = tuple(
            f"-{prompt_type}" for prompt_type in prompt_types
        )

        invalid_keys: set[str] = set()
        invalid_task_messages: set[str] = set()

        for task_key in task_to_prompt:
            # task_key may be a compound key of the form "{task_name}-{prompt_type}". A task_name may contain a "-"
            # character (this occurs in ~12% of task names), so rsplit is used to separate a valid prompt_type postfix
            # from the unvalidated task_name.
            if task_key.endswith(valid_prompt_type_endings):
                task_name = task_key.rsplit("-", 1)[0]
            else:
                task_name = task_key

            if task_name not in task_types and task_name not in prompt_types:
                try:
                    from mteb.get_tasks import get_task

                    get_task(task_name=task_name)
                except KeyError:
                    msg = f"Task name {task_name} is not valid. {valid_keys_msg}"
                    logger.warning(msg)
                    warnings.warn(msg, stacklevel=2)
                    invalid_task_messages.add(msg)
                    invalid_keys.add(task_key)

        if raise_for_invalid_keys and invalid_task_messages:
            raise KeyError(invalid_task_messages)
        if raise_for_invalid_keys:
            return task_to_prompt
        return {
            k: v for k, v in task_to_prompt.items() if k not in invalid_keys
        }, tuple(invalid_task_messages)

    def get_instruction(
        self,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None,
    ) -> str:
        """Get the instruction/prompt to be used for encoding sentences.

        Args:
            task_metadata: The metadata of the task. Sentence-transformers uses this to
                determine which prompt to use from a specified dictionary.
                The order of priorities for prompt selection is defined by `prompt_priority`, by default:
                    1. Specific task prompt
                    2. Specific task type prompt
                    3. Specific prompt type
                    4. Default prompt from the task definition
            prompt_type: The name type of prompt.

        Returns:
            The instruction/prompt to be used for encoding sentences.
        """
        prompt = task_metadata.prompt
        prompt_dict_keys: dict[PromptSource, str | None] = {
            PromptSource.CUSTOM_PROMPT: get_prompt_task_name(task_metadata.name),
            PromptSource.TASK_TYPE_PROMPT: task_metadata.type,
            PromptSource.ENCODE_TYPE_PROMPT: prompt_type.value if prompt_type else None,
        }
        for source in self.prompt_priority:
            if source == PromptSource.DEFAULT_TASK_PROMPT:
                task_prompt = task_metadata.prompt
                if isinstance(task_prompt, dict) and prompt_type:
                    has_task_prompt = bool(task_prompt.get(prompt_type.value))
                else:
                    has_task_prompt = bool(task_prompt)
                if has_task_prompt:
                    break
                continue
            key = prompt_dict_keys[source]
            if self.prompts_dict and key and key in self.prompts_dict:
                prompt = self.prompts_dict[key]
                break

        if prompt is not None and not isinstance(prompt, str):
            type_prompt = prompt.get(prompt_type.value) if prompt_type else None
            if isinstance(type_prompt, str) and type_prompt:
                return type_prompt
            msg = f"Prompt type '{prompt_type}' not found in task metadata for task '{task_metadata.name}'."
            logger.warning(msg)
            warnings.warn(msg, stacklevel=2)
            return ""

        if prompt:
            return prompt

        from mteb.abstasks.abstask import get_abstask_prompt

        return get_abstask_prompt(task_metadata.name)

    def format_instruction(
        self, instruction: str, prompt_type: PromptType | None = None
    ) -> str:
        """Format the instruction using the instruction template.

        Args:
            instruction: The instruction to be formatted.
            prompt_type: The name type of prompt.
        """
        if self.instruction_template is None:
            raise ValueError(
                "Attempting to format an instruction without an instruction template."
            )
        if isinstance(self.instruction_template, str):
            if "{instruction}" not in self.instruction_template:
                raise ValueError(
                    "Instruction template must contain the string '{instruction}'."
                )
            return self.instruction_template.format(instruction=instruction)
        return self.instruction_template(instruction, prompt_type)

    def get_task_instruction(
        self,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None,
    ) -> str:
        """Create the instruction to be used for encoding sentences.

        Args:
            task_metadata: The metadata of the task
            prompt_type: The name type of prompt.

        Returns:
            The instruction to be used for encoding sentences.
        """
        instruction = self.get_instruction(task_metadata, prompt_type)
        # Always invoke callables. Issue https://github.com/embeddings-benchmark/mteb/issues/4683
        if self.instruction_template and (
            callable(self.instruction_template) or len(instruction) > 0
        ):
            return self.format_instruction(instruction, prompt_type)
        return instruction

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute the similarity between two collections of embeddings.

        The output will be a matrix with the similarity scores between all embeddings from the first parameter and all
        embeddings from the second parameter. This differs from similarity_pairwise which computes the similarity
        between corresponding pairs of embeddings.

        Read more at: https://www.sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html#sentence_transformers.SentenceTransformer.similarity

        Args:
            embeddings1: [num_embeddings_1, embedding_dim] or [embedding_dim]-shaped numpy array or torch tensor.
            embeddings2: [num_embeddings_2, embedding_dim] or [embedding_dim]-shaped numpy array or torch tensor.

        Returns:
            A [num_embeddings_1, num_embeddings_2]-shaped torch tensor with similarity scores.
        """
        if self.mteb_model_meta is None or (
            self.mteb_model_meta is not None
            and self.mteb_model_meta.similarity_fn_name is None
        ):
            if (
                hasattr(self, "model")
                and hasattr(self.model, "similarity")
                and callable(self.model.similarity)
            ):
                arr = self.model.similarity(
                    _upcast_low_precision(embeddings1),
                    _upcast_low_precision(embeddings2),
                )
                # We assume that the model returns an Array-like object:
                arr = cast("Array", arr)
                return arr
            return cos_sim(embeddings1, embeddings2)
        return select_similarity(
            embeddings1, embeddings2, self.mteb_model_meta.similarity_fn_name
        )

    def similarity_pairwise(
        self,
        embeddings1: Array,
        embeddings2: Array,
    ) -> Array:
        """Compute the similarity between two collections of embeddings. The output will be a vector with the similarity scores between each pair of embeddings.

        Read more at: https://www.sbert.net/docs/package_reference/sentence_transformer/SentenceTransformer.html#sentence_transformers.SentenceTransformer.similarity_pairwise

        Args:
            embeddings1: [num_embeddings, embedding_dim] or [embedding_dim]-shaped numpy array or torch tensor.
            embeddings2: [num_embeddings, embedding_dim] or [embedding_dim]-shaped numpy array or torch tensor.

        Returns:
            A [num_embeddings]-shaped torch tensor with pairwise similarity scores.
        """
        if self.mteb_model_meta is None or (
            self.mteb_model_meta is not None
            and self.mteb_model_meta.similarity_fn_name is None
        ):
            if (
                hasattr(self, "model")
                and hasattr(self.model, "similarity_pairwise")
                and callable(self.model.similarity_pairwise)
            ):
                arr = self.model.similarity_pairwise(
                    _upcast_low_precision(embeddings1),
                    _upcast_low_precision(embeddings2),
                )
                # We assume that the model returns an Array-like object:
                arr = cast("Array", arr)
                return arr
            return pairwise_cos_sim(embeddings1, embeddings2)
        return select_pairwise_similarity(
            embeddings1, embeddings2, self.mteb_model_meta.similarity_fn_name
        )

    @abstractmethod
    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        """Encodes the given sentences using the encoder.

        Args:
            inputs: Batch of inputs to encode.
            task_metadata: The metadata of the task. Sentence-transformers uses this to
                determine which prompt to use from a specified dictionary.
                The order of priorities for prompt selection are:
                    1. Composed prompt of task name + prompt type
                    2. Specific task prompt
                    3. Composed prompt of task type + prompt type
                    4. Specific task type prompt
                    5. Specific prompt type
            hf_split: Split of current task
            hf_subset: Subset of current task
            prompt_type: The name type of prompt.
            **kwargs: Additional arguments to pass to the encoder.

        Returns:
            The encoded input in a numpy array or torch tensor of the shape (Number of sentences) x (Embedding dimension).
        """
        raise NotImplementedError(
            "The encode method must be implemented in the subclass."
        )


def get_prompt_name(  # noqa: PLR0911
    model_prompts: dict[str, str] | None,
    task_metadata: TaskMetadata,
    prompt_type: PromptType | None,
) -> str | None:
    """A wrapper function around the model.encode method that handles the prompt_name argument and standardizes the output to a numpy array.

    The order of priorities for prompt selection are:
        1. Composed prompt of task name + prompt type
        2. Specific task prompt
        3. Composed prompt of task type + prompt type
        4. Specific task type prompt
        5. Specific prompt type

    Args:
        model_prompts: A dictionary of prompts to be used for encoding sentences.
        task_metadata: The task name to use for building the encoding prompt
        prompt_type: The prompt type (e.g. "query" | "document") to use for building the encoding prompt

    Returns:
        The name of the prompt to use, or None if no prompt is found.
    """
    if model_prompts is None:
        return None
    task_type = task_metadata.type
    prompt_type_value = prompt_type.value if prompt_type else None
    task_name = get_prompt_task_name(task_metadata.name)

    if (
        task_name
        and prompt_type
        and f"{task_name}-{prompt_type_value}" in model_prompts
    ):
        return f"{task_name}-{prompt_type_value}"
    if task_name and task_name in model_prompts:
        return task_name
    if prompt_type and f"{task_type}-{prompt_type_value}" in model_prompts:
        return f"{task_type}-{prompt_type_value}"
    if task_type in model_prompts:
        return task_type
    if prompt_type and prompt_type_value in model_prompts:
        return prompt_type_value
    logger.info(
        "No combination of task name and prompt type was found in model prompts."
    )
    return None


def get_prompt(
    model_prompts: dict[str, str] | None,
    task_metadata: TaskMetadata,
    prompt_type: PromptType | None,
) -> str | None:
    """Get the prompt to be used for encoding sentences.

    Args:
        model_prompts: A dictionary of prompts to be used for encoding sentences.
        task_metadata: The metadata of the task.
        prompt_type: The name type of prompt.
    """
    if not model_prompts:
        return None
    prompt_name = get_prompt_name(model_prompts, task_metadata, prompt_type)
    return model_prompts.get(prompt_name) if prompt_name else None


def _get_prompt_prefix(
    encoder: AbsEncoder,
    task_metadata: TaskMetadata,
    prompt_type: PromptType | None,
    *,
    use_instructions: bool,
    apply_instruction_to_documents: bool,
) -> str:
    """Get the text to prepend to each input, for encoders that keep their prompts in `prompts_dict`.

    `prompts_dict` is looked up with `get_prompt` in both modes, so the same keys (including
    `"{task_name}-{prompt_type}"`) work with and without instructions.

    Args:
        encoder: The encoder, which provides `prompts_dict` and `instruction_template`.
        task_metadata: The metadata of the task.
        prompt_type: The name type of prompt.
        use_instructions: If False, the matching `prompts_dict` value is used as is, or no prefix if none
            matches. If True, a task without a matching key falls back to its own prompt
            (see `AbsEncoder.get_instruction`), and the result is formatted with `instruction_template`.
        apply_instruction_to_documents: If False and `use_instructions` is True, documents get no prefix.

    Returns:
        The prefix, or an empty string for none.
    """
    prompt = get_prompt(encoder.prompts_dict, task_metadata, prompt_type)
    if not use_instructions:
        return prompt or ""
    if not apply_instruction_to_documents and prompt_type == PromptType.document:
        logger.info("No instruction used for documents")
        return ""
    if prompt is None:
        prompt = encoder.get_instruction(task_metadata, prompt_type)
    # Always invoke callables. Issue https://github.com/embeddings-benchmark/mteb/issues/4683
    if encoder.instruction_template and (
        callable(encoder.instruction_template) or prompt
    ):
        return encoder.format_instruction(prompt, prompt_type)
    return prompt
