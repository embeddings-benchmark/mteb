from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, cast, get_args

from mteb.abstasks.task_metadata import TaskCategory
from mteb.models.models_protocols import (
    CrossEncoderProtocol,
    EncoderProtocol,
    SearchProtocol,
)
from mteb.types import PromptType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models.model_meta import ModelMeta
    from mteb.models.models_protocols import MTEBModels
    from mteb.types import (
        Array,
        BatchedInput,
        CorpusDatasetType,
        EncodeKwargs,
        Modalities,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )


_MODALITY_COLUMNS = {
    "text": {"body", "conversation", "instruction", "query", "text", "title"},
    "image": {"image"},
    "audio": {"audio"},
    "video": {"video", "video_metadata"},
}

_MODALITY_CATEGORY_CODES = {
    "video": "v",
    "image": "i",
    "audio": "a",
    "text": "t",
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
    """Wrap a model and select which task modalities it receives."""

    def __new__(
        cls, model: MTEBModels | None = None, *_args: Any, **_kwargs: Any
    ) -> Self:
        """Choose an implementation with the wrapped model's protocols."""
        if cls is not ModalityFilterWrapper or model is None:
            return object.__new__(cls)

        is_encoder = isinstance(model, EncoderProtocol)
        is_cross_encoder = isinstance(model, CrossEncoderProtocol)
        is_search = isinstance(model, SearchProtocol)
        wrapper_types = {
            (True, False, False): _EncoderModalityFilterWrapper,
            (False, True, False): _CrossEncoderModalityFilterWrapper,
            (False, False, True): _SearchModalityFilterWrapper,
            (True, False, True): _EncoderSearchModalityFilterWrapper,
            (False, True, True): _CrossEncoderSearchModalityFilterWrapper,
        }
        wrapper_type = wrapper_types.get((is_encoder, is_cross_encoder, is_search))
        if wrapper_type is None:
            raise TypeError(
                "ModalityFilterWrapper requires an EncoderProtocol, "
                "CrossEncoderProtocol, or SearchProtocol model."
            )
        return cast("Self", super().__new__(wrapper_type))

    def __init__(
        self,
        model: MTEBModels,
        corpus_modalities: Sequence[Modalities] | None = None,
        query_modalities: Sequence[Modalities] | None = None,
        modalities: Sequence[Modalities] | None = None,
    ) -> None:
        """Initialize the modality filter.

        Args:
            model: Model to wrap.
            corpus_modalities: Modalities retained for retrieval documents.
            query_modalities: Modalities retained for retrieval queries.
            modalities: Modalities retained when no side-specific selection is set.
        """
        if isinstance(model, ModalityFilterWrapper):
            raise ValueError("Cannot wrap an already modality-filtered model.")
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

    def _filter_for(
        self,
        inputs: DataLoader[BatchedInput],
        prompt_type: PromptType | None,
        *,
        task_metadata: TaskMetadata,
    ) -> DataLoader[BatchedInput]:
        selection = self._selection_for(prompt_type)
        if selection is not None:
            covers_task = set(selection) >= set(
                task_metadata.get_modalities(prompt_type)
            )
            inputs = self._filter_inputs(inputs, selection, covers_task)
        return inputs

    def _filter_dataset_for(
        self,
        inputs: CorpusDatasetType | QueryDatasetType,
        prompt_type: PromptType,
        *,
        task_metadata: TaskMetadata,
    ) -> CorpusDatasetType | QueryDatasetType:
        from torch.utils.data import DataLoader

        filtered = self._filter_for(
            DataLoader(cast("Any", inputs)),
            prompt_type,
            task_metadata=task_metadata,
        )
        return cast("CorpusDatasetType | QueryDatasetType", filtered.dataset)

    def _filtered_task_metadata(self, task_metadata: TaskMetadata) -> TaskMetadata:
        query_modalities = self._selection_for(PromptType.query) or tuple(
            task_metadata.get_modalities(PromptType.query)
        )
        document_modalities = self._selection_for(PromptType.document) or tuple(
            task_metadata.get_modalities(PromptType.document)
        )
        query_category = "".join(
            code
            for modality, code in _MODALITY_CATEGORY_CODES.items()
            if modality in query_modalities
        )
        document_category = "".join(
            code
            for modality, code in _MODALITY_CATEGORY_CODES.items()
            if modality in document_modalities
        )
        category = f"{query_category}2{document_category}"
        if category not in get_args(TaskCategory):
            raise ValueError(
                f"Modality selection gives task category {category!r}, "
                "which is not a TaskCategory."
            )
        modalities = sorted(set(query_modalities) | set(document_modalities))
        return task_metadata.model_copy(
            update={
                "category": category,
                "modalities": modalities,
            }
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


class _EncoderModalityFilterWrapper(ModalityFilterWrapper):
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
        inputs = self._filter_for(inputs, prompt_type, task_metadata=task_metadata)
        model = cast("EncoderProtocol", self.model)
        return model.encode(
            inputs,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )

    def similarity(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute similarity with the wrapped encoder."""
        model = cast("EncoderProtocol", self.model)
        return model.similarity(embeddings1, embeddings2)

    def similarity_pairwise(self, embeddings1: Array, embeddings2: Array) -> Array:
        """Compute pairwise similarity with the wrapped encoder."""
        model = cast("EncoderProtocol", self.model)
        return model.similarity_pairwise(embeddings1, embeddings2)


class _CrossEncoderModalityFilterWrapper(ModalityFilterWrapper):
    def predict(
        self,
        inputs1: DataLoader[BatchedInput],
        inputs2: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        """Predict after filtering query and document inputs."""
        inputs1 = self._filter_for(
            inputs1, PromptType.query, task_metadata=task_metadata
        )
        inputs2 = self._filter_for(
            inputs2, PromptType.document, task_metadata=task_metadata
        )
        model = cast("CrossEncoderProtocol", self.model)
        return model.predict(
            inputs1,
            inputs2,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            prompt_type=prompt_type,
            **kwargs,
        )


class _SearchModalityFilterWrapper(ModalityFilterWrapper):
    def index(
        self,
        corpus: CorpusDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None,
        document_prompt_type: PromptType | None = PromptType.document,
        **kwargs: Any,
    ) -> None:
        """Index after filtering corpus inputs."""
        corpus = self._filter_dataset_for(
            corpus, PromptType.document, task_metadata=task_metadata
        )
        task_metadata = self._filtered_task_metadata(task_metadata)
        model = cast("SearchProtocol", self.model)
        model.index(
            corpus,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            encode_kwargs=encode_kwargs,
            num_proc=num_proc,
            document_prompt_type=document_prompt_type,
            **kwargs,
        )

    def search(
        self,
        queries: QueryDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        top_k: int,
        encode_kwargs: EncodeKwargs,
        top_ranked: TopRankedDocumentsType | None = None,
        num_proc: int | None,
        query_prompt_type: PromptType | None = PromptType.query,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Search after filtering query inputs."""
        queries = self._filter_dataset_for(
            queries, PromptType.query, task_metadata=task_metadata
        )
        task_metadata = self._filtered_task_metadata(task_metadata)
        model = cast("SearchProtocol", self.model)
        return model.search(
            queries,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            top_k=top_k,
            encode_kwargs=encode_kwargs,
            top_ranked=top_ranked,
            num_proc=num_proc,
            query_prompt_type=query_prompt_type,
            **kwargs,
        )


class _EncoderSearchModalityFilterWrapper(
    _EncoderModalityFilterWrapper, _SearchModalityFilterWrapper
):
    pass


class _CrossEncoderSearchModalityFilterWrapper(
    _CrossEncoderModalityFilterWrapper, _SearchModalityFilterWrapper
):
    pass
