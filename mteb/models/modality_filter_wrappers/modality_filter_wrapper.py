from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.models_protocols import EncoderProtocol
from mteb.types import PromptType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models.model_meta import ModelMeta
    from mteb.types import Array, BatchedInput, Modalities


_MODALITY_COLUMNS = {
    "text": {"body", "conversation", "instruction", "query", "text", "title"},
    "image": {"image"},
    "audio": {"audio"},
    "video": {"video", "video_metadata"},
}


def _normalize_modalities(
    name: str, modalities: Sequence[Modalities] | None
) -> tuple[Modalities, ...] | None:
    if modalities is None:
        return None
    if isinstance(modalities, str) or not modalities:
        raise ValueError(f"{name} must be a non-empty sequence of modalities.")
    unknown = set(modalities) - _MODALITY_COLUMNS.keys()
    if unknown:
        raise ValueError(f"Unknown modalities in {name}: {sorted(unknown)}.")
    return tuple(sorted(set(modalities)))


class ModalityFilterWrapper:
    """Wrap an encoder and select which task modalities it receives."""

    def __init__(
        self,
        model: EncoderProtocol,
        corpus_modalities: Sequence[Modalities] | None = None,
        query_modalities: Sequence[Modalities] | None = None,
        modalities: Sequence[Modalities] | None = None,
    ) -> None:
        """Initialize the modality filter.

        Args:
            model: Encoder to wrap.
            corpus_modalities: Modalities retained for retrieval documents.
            query_modalities: Modalities retained for retrieval queries.
            modalities: Modalities retained when no side-specific selection is set.
        """
        if isinstance(model, ModalityFilterWrapper):
            raise ValueError("Cannot wrap an already modality-filtered model.")
        if not isinstance(model, EncoderProtocol):
            raise TypeError("ModalityFilterWrapper requires an EncoderProtocol model.")

        self.model = model
        self.corpus_modalities = _normalize_modalities(
            "corpus_modalities", corpus_modalities
        )
        self.query_modalities = _normalize_modalities(
            "query_modalities", query_modalities
        )
        self.modalities = _normalize_modalities("modalities", modalities)
        supported_modalities = set(model.mteb_model_meta.modalities)
        selected_modalities = set().union(
            self.corpus_modalities or (),
            self.query_modalities or (),
            self.modalities or (),
        )
        unsupported_modalities = selected_modalities - supported_modalities
        if supported_modalities and unsupported_modalities:
            raise ValueError(
                f"Unsupported modalities: {sorted(unsupported_modalities)}; "
                f"model supports {sorted(supported_modalities)}."
            )
        if not any(
            selection is not None
            for selection in (
                self.corpus_modalities,
                self.query_modalities,
                self.modalities,
            )
        ):
            raise ValueError("At least one modality selection must be provided.")

        experiment_kwargs = dict(model.mteb_model_meta.experiment_kwargs or {})
        for name in ("corpus_modalities", "query_modalities", "modalities"):
            selection = getattr(self, name)
            if selection is not None:
                experiment_kwargs[name] = list(selection)
        self._mteb_model_meta = model.mteb_model_meta.model_copy(
            update={"experiment_kwargs": experiment_kwargs}
        )

    @property
    def mteb_model_meta(self) -> ModelMeta:
        """The wrapped model metadata with the modality selection recorded."""
        return self._mteb_model_meta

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
        """Encode inputs after removing unselected modality columns."""
        if (
            prompt_type not in {PromptType.query, PromptType.document}
            and self.modalities is None
            and (
                self.query_modalities is not None or self.corpus_modalities is not None
            )
        ):
            raise ValueError(
                "This task does not separate queries and documents in encode calls; "
                "use modalities instead of a side-specific selection."
            )
        selection = self._selection_for(prompt_type)
        if selection is not None:
            covers_task = set(selection) >= set(
                task_metadata.get_modalities(prompt_type)
            )
            inputs = self._filter_inputs(inputs, selection, covers_task)
        return self.model.encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )

    def _selection_for(
        self, prompt_type: PromptType | None
    ) -> tuple[Modalities, ...] | None:
        if prompt_type == PromptType.query:
            return self.query_modalities or self.modalities
        if prompt_type == PromptType.document:
            return self.corpus_modalities or self.modalities
        return self.modalities

    @staticmethod
    def _filter_inputs(
        inputs: DataLoader[BatchedInput],
        selection: tuple[Modalities, ...],
        covers_task: bool,
    ) -> DataLoader[BatchedInput]:
        from datasets import Dataset
        from torch.utils.data import DataLoader

        dataset: Any = inputs.dataset
        if not isinstance(dataset, Dataset):
            if covers_task:
                return inputs
            raise TypeError("ModalityFilterWrapper requires a datasets.Dataset input.")
        available_columns = set(dataset.features)
        selected_columns = set().union(
            *(_MODALITY_COLUMNS[modality] for modality in selection)
        )
        if not selected_columns.intersection(available_columns):
            raise ValueError(
                f"Modality selection {list(selection)} has no matching input columns; "
                f"available columns are {sorted(available_columns)}."
            )
        columns_to_drop = available_columns.intersection(
            set().union(
                *(
                    columns
                    for modality, columns in _MODALITY_COLUMNS.items()
                    if modality not in selection
                )
            )
        )
        if not columns_to_drop:
            return inputs
        filtered = dataset.remove_columns(sorted(columns_to_drop))
        return DataLoader(
            filtered,
            batch_size=inputs.batch_size,
            collate_fn=inputs.collate_fn,
            num_workers=inputs.num_workers,
            shuffle=False,
        )

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute similarity with the wrapped encoder."""
        return self.model.similarity(embeddings1, embeddings2)

    def similarity_pairwise(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute pairwise similarity with the wrapped encoder."""
        return self.model.similarity_pairwise(embeddings1, embeddings2)
