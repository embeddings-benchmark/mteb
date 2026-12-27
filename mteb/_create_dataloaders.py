from __future__ import annotations

import hashlib
import logging
import warnings
from typing import TYPE_CHECKING, Any, cast

from datasets import Dataset, Image

from mteb._fast_column import fast_column_to_list
from mteb.types import (
    ConversationTurn,
    PromptType,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch.utils.data import DataLoader
    from torch.utils.data import Dataset as TorchDataset

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import (
        Array,
        BatchedInput,
        Conversation,
    )
    from mteb.types._encoder_io import (
        TextInput,
    )

logger = logging.getLogger(__name__)


def _create_dataloader_from_texts(
    text: list[str],
    batch_size: int = 32,
    num_proc: int | None = None,
    **kwargs: Any,
) -> DataLoader[TextInput]:
    """Create a dataloader from a list of text.

    Args:
        text: A list of text to create a dataloader from.
        batch_size: Batch size for the dataloader.
        num_proc: Number of processes to use.
        kwargs: Not used, present catching extra arguments.

    Returns:
        A dataloader with the text.
    """
    from torch.utils.data import DataLoader

    dataset = Dataset.from_dict({"text": text})
    return DataLoader(
        cast("TorchDataset[TextInput]", dataset),
        batch_size=batch_size,
        num_workers=num_proc if num_proc is not None and num_proc > 1 else 0,
    )


def _corpus_to_dict(
    row: dict[str, Any],
) -> dict[str, str]:
    title = row.get("title")
    text = (
        (title + " " + row["text"]).strip()
        if title is not None and len(title) > 0
        else row["text"].strip()
    )
    new_row = {
        "id": row["id"],
        "text": text,
        "body": row["text"],
    }
    # dataloaders can't handle None
    if "title" in row:
        new_row["title"] = title if title is not None else ""
    return new_row


def _combine_queries_with_instruction_text(dataset: Dataset) -> Dataset:
    texts = fast_column_to_list(dataset, "text")
    if "query" in dataset.column_names:
        dataset = dataset.remove_columns(["query"])
    dataset = dataset.add_column("query", texts)
    if "instruction" in dataset.column_names:
        instructions = [
            instr or "" for instr in fast_column_to_list(dataset, "instruction")
        ]
        new_texts = [
            t + " " + instr if instr else t
            for t, instr in zip(texts, instructions, strict=True)
        ]
        dataset = (
            dataset.remove_columns(["text", "instruction"])
            .add_column("text", new_texts)
            .add_column("instruction", instructions)
        )
    return dataset


def _convert_conv_history_to_query(
    row: dict[str, str | list[str] | Conversation | None],
) -> dict[str, str | Conversation]:
    """Convert a conversation history to a single query string.

    If row "conversation" is a list of strings, it will be joined with "; " and the role will be set to "user".
    If row "conversation" is a list of dictionaries, it will be converted to a string with the format "role: content; role: content; ...".

    Returns:
        The updated row with the "query" and "text" fields set to the conversation string, and the "conversation" field set to the list of ConversationTurn.
    """
    conversation = row["text"]
    if not isinstance(conversation, list) or not conversation:
        raise ValueError("Conversations must be a list with at least one turn")

    if isinstance(conversation[0], str):
        messages: list[str] = []
        for i, message in enumerate(conversation):
            if not isinstance(message, str):
                raise ValueError(
                    f"Turn {i} is not a string. A conversation must be a list of only strings or only dictionaries."
                )
            messages.append(message)
        conv_str = "; ".join(messages)
        current_conversation = [
            ConversationTurn(role="user", content=message) for message in messages
        ]
        warnings.warn(
            "Conversations are a list of strings. Used 'user' role for all turns.",
            category=UserWarning,
            stacklevel=2,
        )
    elif isinstance(conversation[0], dict):
        conv = []
        current_conversation = []
        for i, turn in enumerate(conversation):
            error_msg = (
                "When converting conversations lists of dictionary to string, each turn in the conversation "
                "must be a dictionary with 'role' and 'content' keys"
            )
            if not isinstance(turn, dict):
                raise ValueError(f"Turn {i} is not a dictionary. " + error_msg)

            # check for keys 'role' and 'content' in the dictionary, if not found, raise an error
            if "role" not in turn:
                raise ValueError("Key 'role' not found in the dictionary. " + error_msg)
            if "content" not in turn:
                raise ValueError(
                    "Key 'content' not found in the dictionary. " + error_msg
                )
            current_conversation.append(
                ConversationTurn(role=turn["role"], content=turn["content"])
            )
            conv.append(f"{turn['role']}: {turn['content']}")
        conv_str = "; ".join(conv)
    else:
        raise ValueError(
            "Conversations must be a list consisting of strings or dictionaries with 'role' and 'content' keys"
        )

    instruction = cast("str | None", row.get("instruction")) or ""
    text = f"{instruction} {conv_str}" if instruction else conv_str
    result: dict[str, str | Conversation] = {
        "query": conv_str,
        "text": text,
        "conversation": current_conversation,
    }
    if "instruction" in row:
        result["instruction"] = instruction
    return result


def _retrieval_texts(dataset: Dataset, prompt_type: PromptType) -> list[str]:
    """The text of each corpus entry or query of a retrieval task, as the model reads it.

    A document is its title and text joined, a query is its text followed by its instruction, and a conversation is
    flattened into a single string, with its instruction in front. Conversations are handled first, as the dataloader
    does, because an instruction cannot be appended to the list of turns a conversation arrives as.

    Args:
        dataset: The corpus or the queries.
        prompt_type: `PromptType.document` for the corpus, `PromptType.query` for the queries.

    Returns:
        One text per entry of `dataset`.
    """
    if len(dataset) == 0:
        return []
    if prompt_type == PromptType.document:
        dataset = dataset.map(_corpus_to_dict)
    # a query is either a conversation or a text with an optional instruction
    elif isinstance(dataset["text"][0], dict | list):
        dataset = dataset.map(_convert_conv_history_to_query)
    elif "instruction" in dataset.column_names:
        dataset = _combine_queries_with_instruction_text(dataset)
    return cast("list[str]", dataset["text"])


def _unique_text_rows(dataset: Dataset) -> tuple[list[int], list[int]]:
    """Find the first row of each distinct text, so that each text can be encoded once.

    Args:
        dataset: A dataset with a `text` column of strings.

    Returns:
        The first row of each distinct text, in order, and each row's position among those rows.
    """
    texts = fast_column_to_list(dataset, "text")
    first_rows: dict[str, int] = {}
    for row, text in enumerate(texts):
        first_rows.setdefault(text, row)
    positions = {text: i for i, text in enumerate(first_rows)}
    return list(first_rows.values()), [positions[text] for text in texts]


def _unique_rows(dataset: Dataset) -> tuple[list[int], list[int]]:
    """Find the first row of each distinct input of any modality, so that each input can be encoded once.

    Images, audio and videos are compared by their stored bytes, without decoding them.

    Args:
        dataset: A dataset with only the columns that the model reads.

    Returns:
        The first row of each distinct input, in order, and each row's position among those rows.
    """
    first_rows: dict[bytes, int] = {}
    positions: list[int] = []
    for batch in dataset.with_format("arrow").iter(batch_size=32):
        columns = batch.columns
        # HF Image/Audio/Video features are Arrow structs of (bytes, path).
        is_media = [
            hasattr(col.type, "get_field_index")
            and col.type.num_fields == 2
            and {col.type[i].name for i in range(2)} == {"bytes", "path"}
            and str(col.type[col.type.get_field_index("bytes")].type)
            in {"binary", "large_binary"}
            for col in columns
        ]
        for row_idx in range(batch.num_rows):
            digest = hashlib.sha256()
            for col, media in zip(columns, is_media, strict=True):
                scalar = col[row_idx]
                if media and scalar.is_valid:
                    bytes_scalar = scalar["bytes"]
                    if bytes_scalar.is_valid:
                        digest.update(b"B")
                        digest.update(
                            hashlib.sha256(
                                memoryview(bytes_scalar.as_buffer())
                            ).digest()
                        )
                        continue
                digest.update(b"R")
                digest.update(hashlib.sha256(repr(scalar.as_py()).encode()).digest())
            positions.append(first_rows.setdefault(digest.digest(), len(positions)))
    unique = {row: i for i, row in enumerate(first_rows.values())}
    return list(unique), [unique[row] for row in positions]


def _select_embedding_rows(embeddings: Array, indices: list[int]) -> Array:
    """Select rows while preserving sparse tensors and variable-length token lists."""
    import torch

    if isinstance(embeddings, list):
        return cast("Array", [embeddings[i] for i in indices])
    if isinstance(embeddings, torch.Tensor):
        # Sparse tensors do not support indexing with a list.
        rows = torch.tensor(indices, device=embeddings.device)
        return embeddings.index_select(0, rows)
    return embeddings[indices]


def _transform_image_to_rgb(
    image: Any,  # noqa: ANN401
    transform: Callable[[Any], Any] | None = None,
) -> Any:  # noqa: ANN401
    """Convert PIL images to RGB and apply the optional transform to any input."""
    from PIL import Image as PILImage

    if isinstance(image, PILImage.Image) and image.mode != "RGB":
        image = image.convert("RGB")
    if transform is not None:
        return transform(image)
    return image


def _convert_images_to_rgb(
    example: dict[str, Any],
    image_col_name: str = "image",
    transform: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    if image_col_name not in example:
        return example
    example[image_col_name] = _transform_image_to_rgb(
        example[image_col_name], transform
    )
    return example


def _prepare_image_dataset(
    dataset: Dataset,
    image_column_name: str | None = None,
    transform: Callable[[Any], Any] | None = None,
    num_proc: int | None = None,
) -> Dataset:
    """Prepare the image dataset by converting images to RGB and applying transformations."""
    if (
        image_column_name
        and image_column_name in dataset.column_names
        and "image" not in dataset.column_names
    ):
        dataset = dataset.rename_column(image_column_name, "image")
    # don't process image if it's already in the correct format
    if isinstance(dataset.features["image"], Image):
        return dataset
    return dataset.map(
        _convert_images_to_rgb,
        fn_kwargs={"image_col_name": "image", "transform": transform},
        desc="Converting images to RGB",
        num_proc=num_proc,
    )


def _custom_collate_fn(batch: list[dict[str, Any]]) -> BatchedInput:
    """Custom collate function for DataLoader.

    - For the "image", "conversation" key, leave the images as a list (to avoid stacking errors).
    - For other keys, use the default collate.

    Args:
        batch: A list of dictionaries to collate.

    Returns:
        A collated dictionary.
    """
    from torch.utils.data import default_collate

    collated = {}
    for key in batch[0]:
        if key in (  # noqa: PLR6201
            "image",  # images can be with different sizes
            "conversation",  # conversations are lists of varying lengths
            "audio",  # audio can have different lengths
            "video",  # video can have different lengths
        ):
            collated[key] = [item[key] for item in batch]
        else:
            if any(item[key] is None for item in batch):
                raise ValueError(f"Found None in batch for key '{key}'")
            collated[key] = default_collate([item[key] for item in batch])
    return cast("BatchedInput", collated)


def _prepare_dataset(
    dataset: Dataset,
    task_metadata: TaskMetadata,
    prompt_type: PromptType | None = None,
    input_column: str | None = None,
    num_proc: int | None = None,
) -> Dataset:
    """Apply all modality-specific transformations to the dataset.

    Args:
        dataset: The dataset to prepare.
        task_metadata: The metadata of the task.
        prompt_type: The type of prompt.
        input_column: The column to use as input. If None, it will use the first column that matches the modality.
        num_proc: Number of processes.

    Returns the transformed Dataset (no DataLoader wrapping).
    """
    modalities = task_metadata.get_modalities(prompt_type)

    if prompt_type is None and modalities == ["text"] and input_column is not None:
        return dataset.select_columns([input_column]).rename_columns(
            {input_column: "text"}
        )

    if "text" in modalities:
        if prompt_type == PromptType.document:
            dataset = dataset.map(
                _corpus_to_dict,
                desc="Standardizing text corpus format",
                num_proc=num_proc,
            )
        elif prompt_type == PromptType.query:
            if len(dataset) > 0 and isinstance(dataset["text"][0], dict | list):
                dataset = dataset.map(
                    _convert_conv_history_to_query,
                    desc="Converting conversations to queries",
                    num_proc=num_proc,
                )
            else:
                dataset = _combine_queries_with_instruction_text(dataset)

    if "image" in modalities:
        image_column_name = "image" if input_column is None else input_column
        if image_column_name in dataset.column_names:
            dataset = _prepare_image_dataset(
                dataset,
                image_column_name=image_column_name,
                num_proc=num_proc,
            )
    for modality in ("audio", "video"):
        if modality in modalities and (
            input_column
            and input_column in dataset.column_names
            and modality not in dataset.column_names
        ):
            dataset = dataset.rename_column(input_column, modality)

    # Drop modality columns not needed for this prompt type to avoid
    # None values in the collate function (e.g. text=None in image-only corpus)
    all_modality_columns = {"text", "image", "audio", "video"}
    for col in all_modality_columns - set(modalities):
        if col in dataset.column_names:
            dataset = dataset.remove_columns(col)

    return dataset


def create_dataloader(
    dataset: Dataset,
    *,
    task_metadata: TaskMetadata,
    prompt_type: PromptType | None = None,
    input_column: str | Sequence[str] | None = None,
    batch_size: int = 32,
    num_proc: int | None = None,
    **kwargs: Any,
) -> DataLoader[BatchedInput]:
    """Create a dataloader from a dataset.

    If prompt_type is None, it will create a dataloader based on the modalities of the task.
    if prompt_type is provided, it will create a dataloader for the specified prompt type.

    Args:
        dataset: The dataset to create a dataloader from.
        task_metadata: The metadata of the task.
        prompt_type: The type of prompt to create a dataloader for. If None, it will be inferred from the task metadata.
        input_column: The column(s) to use as input. If a string, used for column renaming.
            If a Sequence, columns are assumed to already match modality names. If None, inferred from task metadata.
        batch_size: The batch size for the dataloader.
        num_proc: The number of processes to use for dataset processing.
        **kwargs: Additional arguments to pass to the dataloader creation functions.

    Returns:
        A dataloader for the dataset.
    """
    from torch.utils.data import DataLoader

    # Sequence means columns already match modality names, no renaming needed
    _input_column = input_column if isinstance(input_column, str) else None

    prepared = _prepare_dataset(
        dataset,
        task_metadata,
        prompt_type=prompt_type,
        input_column=_input_column,
        num_proc=num_proc,
    )

    return DataLoader(
        cast("TorchDataset[BatchedInput]", prepared),
        batch_size=batch_size,
        collate_fn=_custom_collate_fn,
        num_workers=num_proc if num_proc is not None and num_proc > 1 else 0,
        shuffle=False,
    )
