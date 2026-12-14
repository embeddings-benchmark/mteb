from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from tqdm.auto import tqdm
from typing_extensions import deprecated

from mteb._requires_package import _is_package_available
from mteb.types import PromptType

from .abs_encoder import AbsEncoder, PromptSource
from .sentence_transformer_wrapper import _capture_scoring_device, _score_on_device

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs


logger = logging.getLogger(__name__)


@deprecated(
    "`instruct_wrapper` is deprecated and will be removed in future versions. "
    "Please use `InstructSentenceTransformerModel` instead."
)
def instruct_wrapper(
    model_name_or_path: str,
    mode: str,
    instruction_template: str | Callable[[str, PromptType | None], str] | None = None,
    device: str | None = None,
    **kwargs: Any,
) -> AbsEncoder:
    """Instruct wrapper for models. Uses GritLM to pass instructions to the model.

    It's recommended to use `InstructSentenceTransformerModel` instead of this wrapper for models.

    Args:
        model_name_or_path: Model name or path.
        mode: Mode of the model. Either 'query' or 'passage'.
        instruction_template: Instruction template. Should contain the string '{instruction}'.
        device: Device used to load the model.
        **kwargs: Additional arguments to pass to the model.
    """
    warnings.warn(
        "`instruct_wrapper` is deprecated and will be removed in future versions. "
        "Please use `InstructSentenceTransformerModel` instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if not _is_package_available("gritlm"):
        raise ImportError(
            f"gritlm is required for {model_name_or_path}. Please install with `pip install mteb[gritlm]`."
        )
    from gritlm import GritLM  # type: ignore[import-not-found]

    @deprecated(
        "`instruct_wrapper` is deprecated and will be removed in future versions. "
        "Please use `InstructSentenceTransformerModel` instead."
    )
    class InstructGritLMModel(GritLM, AbsEncoder):  # type: ignore[misc]
        def __init__(
            self,
            model_name_or_path: str,
            mode: str,
            device: str | None = None,
            instruction_template: str
            | Callable[[str, PromptType | None], str]
            | None = None,
            **kwargs: Any,
        ) -> None:
            if (
                isinstance(instruction_template, str)
                and "{instruction}" not in instruction_template
            ):
                raise ValueError(
                    "Instruction template must contain the string '{instruction}'."
                )
            if instruction_template is None:
                logger.warning(
                    "No instruction template provided. Instructions will be used as-is."
                )

            if "gte-Qwen" in model_name_or_path:
                logger.warning(
                    "Instructions are used in both query and docs, which may cause performance discrepancies from the original implementation."
                )

            self.instruction_template = instruction_template
            super().__init__(
                model_name_or_path=model_name_or_path,
                mode=mode,
                device=device,
                **kwargs,
            )

        def encode(
            self,
            inputs: DataLoader[BatchedInput],
            *args: Any,
            task_metadata: TaskMetadata,
            hf_split: str,
            hf_subset: str,
            prompt_type: PromptType | None = None,
            **kwargs: Any,
        ) -> Array:
            import torch

            instruction = self.get_instruction(task_metadata, prompt_type)

            if self.instruction_template:
                instruction = self.format_instruction(instruction, prompt_type)
            _inputs = [text for batch in inputs for text in batch["text"]]

            logger.info(
                f"Using instruction: '{instruction}' for task: '{task_metadata.name}'"
            )
            embeddings = super().encode(  # type: ignore[safe-super,call-arg]
                _inputs,  # type: ignore[arg-type]
                *args,
                instruction=instruction,
                **kwargs,
            )
            if isinstance(embeddings, torch.Tensor):
                # sometimes in kwargs can be return_tensors=True
                embeddings = embeddings.cpu().detach().float().numpy()
            return embeddings

    return InstructGritLMModel(  # ty: ignore[deprecated]
        model_name_or_path, mode, instruction_template=instruction_template, **kwargs
    )


class InstructSentenceTransformerModel(AbsEncoder):
    """Instruction wrapper for Sentence Transformer models.

    Supports both text-only and multimodal (text + image + audio + video) inputs.
    When the input dataset exposes image/audio/video features, the encode method
    builds per-sample modality dicts and applies the appropriate collator.
    """

    def __init__(  # noqa: PLR0913
        self,
        model_name: str,
        revision: str,
        *,
        device: str | None = None,
        instruction_template: str
        | Callable[[str, PromptType | None], str]
        | None = None,
        max_seq_length: int | None = None,
        apply_instruction_to_passages: bool = True,
        padding_side: str | None = None,
        add_eos_token: bool = False,
        prompts_dict: dict[str, str] | None = None,
        prompt_priority: Sequence[PromptSource | str] | None = None,
        include_prompt: bool = True,
        embed_dim: int | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
        num_frames: int | None = None,
        min_frames: int = 1,
        target_sampling_rate: int | None = None,
        max_samples: int | None = None,
        **kwargs: Any,
    ):
        """Instruct Sentence Transformer Wrapper. Wrapper that passes instructions to the Sentence Transformer model.

        Applied for models like e5-instruct, jasper, qwen3-vl-embedding, etc.

        Arguments:
            model_name: Model name of the sentence transformers model.
            revision: Revision of the sentence transformers model.
            device: Device used to load the model.
            instruction_template: Model template. Should contain the string '{instruction}'.
            max_seq_length: Maximum sequence length. If None, the maximum sequence length will be read from the model config.
            apply_instruction_to_passages: Whether to apply the instruction template to the passages.
            padding_side: Padding side. If None, the padding side will be read from the model config.
            add_eos_token: Whether to add the eos token to each input example.
            prompts_dict: Dictionary of task names to prompt names. If task name is missing in the dict or prompts dict is None, prompt from task metadata or
                AbsTask.abstask_prompt will be used.
            prompt_priority: Order in which instruction sources (`PromptSource`) are checked. If None, the default
                order of `AbsEncoder.prompt_priority` is used. Putting `PromptSource.DEFAULT_TASK_PROMPT` before
                `PromptSource.TASK_TYPE_PROMPT` and `PromptSource.ENCODE_TYPE_PROMPT` prefers the prompt from the task
                metadata over generic prompts in `prompts_dict`.
            include_prompt: Whether to include the prompt tokens in the pooling.
            embed_dim: The embedding dimension of the model to use.
            fps: Target frames per second for video sampling (multimodal inputs only).
            max_frames: Maximum number of video frames to sample (multimodal inputs only).
            num_frames: Fixed number of video frames to sample (multimodal inputs only).
            min_frames: Minimum number of video frames in FPS mode (multimodal inputs only).
            target_sampling_rate: Audio target sampling rate (multimodal inputs only). Defaults to 16000 when an audio/video collator is applied.
            max_samples: Audio maximum number of samples (multimodal inputs only).
            **kwargs: Kwargs for Sentence Transformer model.
        """
        from sentence_transformers import SentenceTransformer

        if (
            isinstance(instruction_template, str)
            and "{instruction}" not in instruction_template
        ):
            raise ValueError(
                "Instruction template must contain the string '{instruction}'."
            )
        if instruction_template is None:
            logger.warning(
                "No instruction template provided. Instructions will be used as-is."
            )
        if prompt_priority is not None:
            self.prompt_priority = [
                PromptSource.from_str(source) for source in prompt_priority
            ]

        self.instruction_template = instruction_template
        tokenizer_params: dict[str, Any] = {}
        if add_eos_token:
            tokenizer_params["add_eos_token"] = add_eos_token
        if max_seq_length is not None:
            # https://github.com/UKPLab/sentence-transformers/blob/7341bf155b4349b88690b78c84beb5aa658c439f/sentence_transformers/models/Transformer.py#L115
            tokenizer_params["model_max_length"] = max_seq_length
        if padding_side is not None:
            tokenizer_params["padding_side"] = padding_side

        kwargs.setdefault("tokenizer_kwargs", {}).update(tokenizer_params)

        self.model_name = model_name
        self.model = SentenceTransformer(
            model_name,
            revision=revision,
            device=device,
            truncate_dim=embed_dim,
            **kwargs,
        )
        # Captured now: a multi-process pool later moves the model to the CPU
        self._scoring_device = _capture_scoring_device(self.model)
        if max_seq_length:
            # https://github.com/huggingface/sentence-transformers/issues/3575
            self.model.max_seq_length = max_seq_length
        if not include_prompt:
            self.model.set_pooling_include_prompt(include_prompt=False)
        self.apply_instruction_to_passages = apply_instruction_to_passages
        self.prompts_dict = prompts_dict
        self.fps = fps
        self.max_frames = max_frames
        self.num_frames = num_frames
        self.min_frames = min_frames
        self.target_sampling_rate = target_sampling_rate
        self.max_samples = max_samples

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute the similarity between two collections of embeddings on the model's device."""
        return _score_on_device(self, embeddings1, embeddings2)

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
            task_metadata: The metadata of the task. Encoders (e.g. SentenceTransformers) use to
                select the appropriate prompts, with priority given to more specific task/prompt combinations over general ones.

                The order of priorities for prompt selection are:
                    1. Composed prompt of task name + prompt type (query or passage)
                    2. Specific task prompt
                    3. Composed prompt of task type + prompt type (query or passage)
                    4. Specific task type prompt
                    5. Specific prompt type (query or passage)
            hf_split: Split of current task, allows to know some additional information about current split.
                E.g. Current language
            hf_subset: Subset of current task. Similar to `hf_split` to get more information
            prompt_type: The name type of prompt. (query or passage)
            **kwargs: Additional arguments to pass to the encoder.

        Returns:
            The encoded input in a numpy array or torch tensor of the shape (Number of sentences) x (Embedding dimension).
        """
        self._show_progress_bar = kwargs.get("show_progress_bar", True)
        instruction: str | None = self.get_task_instruction(task_metadata, prompt_type)

        # to passage prompts won't be applied to passages
        if (
            not self.apply_instruction_to_passages
            and prompt_type == PromptType.document
        ):
            instruction = None
            logger.info(
                f"No instruction used, because prompt type = {prompt_type.document}"
            )

        if instruction:
            logger.info(
                f"Using instruction: '{instruction}' for task: '{task_metadata.name}'"
            )

        features = inputs.dataset.features  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
        has_video = "video" in features
        has_audio = "audio" in features
        is_multimodal = has_video or has_audio or "image" in features

        if has_video:
            from mteb.models.modality_collators import VideoCollator

            inputs.collate_fn = VideoCollator(
                target_sampling_rate=self.target_sampling_rate or 16000,
                fps=self.fps,
                max_frames=self.max_frames,
                num_frames=self.num_frames,
                max_samples=self.max_samples,
                min_frames=self.min_frames,
            )
        elif has_audio:
            from mteb.models.modality_collators import AudioCollator

            inputs.collate_fn = AudioCollator(
                target_sampling_rate=self.target_sampling_rate or 16000,
                max_samples=self.max_samples,
            )

        if is_multimodal:
            _modality_keys = {"text", "image", "audio", "video"}
            all_embeddings = []
            for batch in tqdm(inputs, desc="Building multimodal embeddings"):
                modality_batch = {k: v for k, v in batch.items() if k in _modality_keys}
                if "video" in modality_batch:
                    # sentence-transformers' video format, which passes the frames'
                    # timing to the processor
                    modality_batch["video"] = [
                        {"array": video, "video_metadata": metadata}
                        if video is not None
                        else None
                        for video, metadata in zip(
                            batch["video"], batch["video_metadata"], strict=True
                        )
                    ]
                batched_input = [
                    dict(zip(modality_batch, sample, strict=True))
                    for sample in zip(*modality_batch.values(), strict=True)
                ]

                embeddings = self.model.encode(
                    batched_input, prompt=instruction, **kwargs
                )
                all_embeddings.append(embeddings)

            return cast("Array", np.concatenate(all_embeddings, axis=0))

        sentences = [text for batch in inputs for text in batch["text"]]
        embeddings = cast(
            "Array",
            self.model.encode(
                sentences,
                prompt=instruction,
                **kwargs,
            ),
        )
        return embeddings
