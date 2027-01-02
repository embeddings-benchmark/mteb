from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from datasets import Dataset
from torch.utils.data import DataLoader

import mteb
from mteb._create_dataloaders import create_dataloader
from mteb.mocks.mock_tasks import MockMultiChoiceTask
from mteb.mocks.mock_tasks.create_mock_samples import create_mock_images
from mteb.models import (
    CrossEncoderModalityFilterWrapper,
    EncoderModalityFilterWrapper,
    SearchModalityFilterWrapper,
)
from mteb.models.models_protocols import (
    CrossEncoderProtocol,
    EncoderProtocol,
    SearchProtocol,
)
from mteb.types import PromptType

# A valid TaskMetadata with both image and text modalities on both sides, reused
# (not re-fetched) as a plain value object: these tests call the wrappers directly
# instead of running a full task through `mteb.evaluate`.
TASK_METADATA = MockMultiChoiceTask.metadata.model_copy(
    update={"category": "it2it", "modalities": ["image", "text"]}
)
ALL_MODALITIES = ("text", "image", "audio", "video")
ALL_MODALITIES_TASK_METADATA = TASK_METADATA.model_copy(
    update={"modalities": list(ALL_MODALITIES)}
)


def test_wrapper_validates_construction():
    encoder = mteb.get_model("mteb/baseline-random-encoder")
    cross_encoder = mteb.get_model("mteb/baseline-random-cross-encoder")
    search = mteb.get_model("mteb/baseline-random-colbert")

    with pytest.raises(TypeError, match="requires an EncoderProtocol"):
        EncoderModalityFilterWrapper(cross_encoder, modalities=["text"])
    with pytest.raises(TypeError, match="requires a CrossEncoderProtocol"):
        CrossEncoderModalityFilterWrapper(encoder, modalities=["text"])
    with pytest.raises(TypeError, match="requires a SearchProtocol"):
        SearchModalityFilterWrapper(encoder, modalities=["text"])

    wrappers = (
        EncoderModalityFilterWrapper(encoder, modalities=["text"]),
        CrossEncoderModalityFilterWrapper(cross_encoder, modalities=["text"]),
        SearchModalityFilterWrapper(search, modalities=["text"]),
    )
    for wrapper in wrappers:
        with pytest.raises(ValueError, match="already modality-filtered"):
            type(wrapper)(wrapper, modalities=["text"])

    encoder.mteb_model_meta = encoder.mteb_model_meta.model_copy(
        update={"modalities": ["text"]}
    )
    with pytest.raises(ValueError, match="Unsupported modalities.*image"):
        EncoderModalityFilterWrapper(encoder, modalities=["image"])


def test_encoder_wrapper_records_experiment_kwargs_and_ignores_unrecognized_columns():
    model = mteb.get_model("mteb/baseline-random-encoder")
    wrapper = EncoderModalityFilterWrapper(
        model, corpus_modalities=["text"], query_modalities=["text", "image"]
    )

    assert wrapper.mteb_model_meta.experiment_kwargs["corpus_modalities"] == ["text"]
    assert wrapper.mteb_model_meta.experiment_kwargs["query_modalities"] == [
        "image",
        "text",
    ]

    # Columns outside the fixed modality->column name map (_MODALITY_COLUMNS) are
    # left untouched: e.g. an image column named "page_image" instead of "image" is
    # neither matched by a modality selection nor dropped when "image" is excluded.
    seen_columns = {}

    def encode(inputs: DataLoader, **kwargs: Any) -> np.ndarray:
        seen_columns["columns"] = set(inputs.dataset.column_names)
        return np.ones((len(inputs.dataset), 10))

    model.encode = encode
    EncoderModalityFilterWrapper(model, modalities=["text"]).encode(
        DataLoader(
            Dataset.from_dict({"id": ["d1"], "text": ["a document"], "page_image": [0]})
        ),
        task_metadata=TASK_METADATA,
        hf_split="test",
        hf_subset="default",
    )

    assert "page_image" in seen_columns["columns"]


@pytest.mark.parametrize("modality", ALL_MODALITIES)
def test_encoder_wrapper_filters_by_modality(modality: str):
    """A single shared `modalities=` selection, as used by non-retrieval tasks,
    filters down to exactly that modality -- for every modality, not just text/image.
    """
    model = mteb.get_model("mteb/baseline-random-encoder")
    seen_columns = {}

    def encode(inputs: DataLoader, **kwargs: Any) -> np.ndarray:
        seen_columns["columns"] = set(inputs.dataset.column_names)
        return np.ones((len(inputs.dataset), 10))

    model.encode = encode
    dataset = Dataset.from_dict(
        {"id": ["d1"], "text": ["doc"], "image": [0], "audio": [0], "video": [0]}
    )
    EncoderModalityFilterWrapper(model, modalities=[modality]).encode(
        DataLoader(dataset),
        task_metadata=ALL_MODALITIES_TASK_METADATA,
        hf_split="test",
        hf_subset="default",
    )

    assert seen_columns["columns"] == {"id", modality}


@pytest.mark.parametrize("modality", ALL_MODALITIES)
def test_encoder_wrapper_filters_retrieval_sides_by_modality(modality: str):
    """Side-specific `query_modalities`/`corpus_modalities` selections, as used by
    retrieval tasks, filter each side independently -- for every modality.
    """
    other = next(m for m in ALL_MODALITIES if m != modality)
    model = mteb.get_model("mteb/baseline-random-encoder")
    seen_columns = {}

    def encode(inputs: DataLoader, **kwargs: Any) -> np.ndarray:
        seen_columns[kwargs["prompt_type"]] = set(inputs.dataset.column_names)
        return np.ones((len(inputs.dataset), 10))

    model.encode = encode
    wrapper = EncoderModalityFilterWrapper(
        model, query_modalities=[modality], corpus_modalities=[other]
    )
    dataset = Dataset.from_dict(
        {"id": ["d1"], "text": ["doc"], "image": [0], "audio": [0], "video": [0]}
    )

    for prompt_type in (PromptType.query, PromptType.document):
        wrapper.encode(
            DataLoader(dataset),
            task_metadata=ALL_MODALITIES_TASK_METADATA,
            hf_split="test",
            hf_subset="default",
            prompt_type=prompt_type,
        )

    assert seen_columns[PromptType.query] == {"id", modality}
    assert seen_columns[PromptType.document] == {"id", other}


@pytest.mark.parametrize("side", ["query_modalities", "corpus_modalities"])
def test_encoder_wrapper_rejects_unsupported_modality_on_either_retrieval_side(
    side: str,
):
    """A retrieval side's selection is validated against the model's declared
    modalities, just like the shared `modalities=` selection: a model that only
    supports text must reject an image selection on either side.
    """
    model = mteb.get_model("mteb/baseline-random-encoder")
    model.mteb_model_meta = model.mteb_model_meta.model_copy(
        update={"modalities": ["text"]}
    )

    with pytest.raises(ValueError, match="Unsupported modalities.*image"):
        EncoderModalityFilterWrapper(model, **{side: ["image"]})


def test_encoder_wrapper_raises_on_invalid_calls():
    model = mteb.get_model("mteb/baseline-random-encoder")

    with pytest.raises(ValueError, match="selection.*available columns.*id"):
        EncoderModalityFilterWrapper(model, modalities=["text", "image"]).encode(
            DataLoader(Dataset.from_dict({"id": ["d1"]})),
            task_metadata=TASK_METADATA,
            hf_split="test",
            hf_subset="default",
        )

    with pytest.raises(ValueError, match="selection.*text.*available columns.*image"):
        EncoderModalityFilterWrapper(model, corpus_modalities=["text"]).encode(
            DataLoader(Dataset.from_dict({"id": ["d1"], "image": [1]})),
            task_metadata=TASK_METADATA,
            hf_split="test",
            hf_subset="default",
            prompt_type=PromptType.document,
        )

    # Raises even if `modalities` is also set: that combination used to silently
    # drop the side-specific selection instead of raising.
    with pytest.raises(ValueError, match="does not separate queries and documents"):
        EncoderModalityFilterWrapper(
            model, modalities=["text"], query_modalities=["image"]
        ).encode(
            DataLoader(Dataset.from_dict({"id": ["d1"], "text": ["doc"]})),
            task_metadata=TASK_METADATA,
            hf_split="test",
            hf_subset="default",
            prompt_type=None,
        )


def test_cross_encoder_wrapper_filters_each_side():
    model = mteb.get_model("mteb/baseline-random-cross-encoder")
    predict = model.predict
    seen_columns = {}

    def capture_predict(
        inputs1: DataLoader, inputs2: DataLoader, **kwargs: Any
    ) -> np.ndarray:
        seen_columns[PromptType.query] = set(inputs1.dataset.column_names)
        seen_columns[PromptType.document] = set(inputs2.dataset.column_names)
        return predict(inputs1, inputs2, **kwargs)

    model.predict = capture_predict
    wrapper = CrossEncoderModalityFilterWrapper(
        model, query_modalities=["text"], corpus_modalities=["image"]
    )

    assert isinstance(wrapper, CrossEncoderProtocol)
    assert not isinstance(wrapper, EncoderProtocol)
    assert not isinstance(wrapper, SearchProtocol)

    # The corpus side keeps its "image" column after filtering, so the real
    # predict() call (captured above) hashes it: it needs a real PIL image, and a
    # dataloader whose collate function can carry one (unlike the default one).
    image = create_mock_images(np.random.default_rng(0), n=1)[0]
    wrapper.predict(
        create_dataloader(
            Dataset.from_dict({"id": ["q1"], "text": ["query"], "image": [image]}),
            task_metadata=TASK_METADATA,
            prompt_type=PromptType.query,
        ),
        create_dataloader(
            Dataset.from_dict({"id": ["d1"], "text": ["doc"], "image": [image]}),
            task_metadata=TASK_METADATA,
            prompt_type=PromptType.document,
        ),
        task_metadata=TASK_METADATA,
        hf_split="test",
        hf_subset="default",
    )

    assert "text" in seen_columns[PromptType.query]
    assert "image" not in seen_columns[PromptType.query]
    assert "image" in seen_columns[PromptType.document]
    assert "text" not in seen_columns[PromptType.document]


def test_search_wrapper_filtered_task_metadata():
    model = mteb.get_model("mteb/baseline-random-colbert")
    task_metadata = TASK_METADATA.model_copy(
        update={"category": "vat2vat", "modalities": ["audio", "text", "video"]}
    )

    wrapper = SearchModalityFilterWrapper(
        model, query_modalities=["text", "video"], corpus_modalities=["video"]
    )
    assert wrapper._filtered_task_metadata(task_metadata).category == "vt2v"

    with pytest.raises(ValueError, match="not a TaskCategory"):
        SearchModalityFilterWrapper(
            model,
            query_modalities=["text", "video"],
            corpus_modalities=["audio", "video"],
        )._filtered_task_metadata(task_metadata)


def test_search_wrapper_filters_each_side():
    model = mteb.get_model("mteb/baseline-random-colbert")
    index = model.index
    search = model.search
    seen_columns = {}

    def capture_index(corpus: Dataset, **kwargs: Any) -> None:
        seen_columns[PromptType.document] = set(corpus.column_names)
        index(corpus, **kwargs)

    def capture_search(queries: Dataset, **kwargs: Any) -> dict[str, dict[str, float]]:
        seen_columns[PromptType.query] = set(queries.column_names)
        return search(queries, **kwargs)

    model.index = capture_index
    model.search = capture_search
    wrapper = SearchModalityFilterWrapper(
        model, query_modalities=["image"], corpus_modalities=["text"]
    )

    assert isinstance(wrapper, SearchProtocol)
    assert not isinstance(wrapper, EncoderProtocol)
    assert not isinstance(wrapper, CrossEncoderProtocol)

    # Each side keeps an "image" column after filtering (query) or none (corpus),
    # and the real index()/search() calls (captured above) hash whatever remains.
    image = create_mock_images(np.random.default_rng(0), n=1)[0]
    corpus = Dataset.from_dict({"id": ["d1"], "text": ["doc"], "image": [image]})
    queries = Dataset.from_dict({"id": ["q1"], "text": ["query"], "image": [image]})

    wrapper.index(
        corpus,
        task_metadata=TASK_METADATA,
        hf_split="test",
        hf_subset="default",
        encode_kwargs={},
        num_proc=None,
    )
    wrapper.search(
        queries,
        task_metadata=TASK_METADATA,
        hf_split="test",
        hf_subset="default",
        top_k=1,
        encode_kwargs={},
        num_proc=None,
    )

    assert "image" in seen_columns[PromptType.query]
    assert "text" not in seen_columns[PromptType.query]
    assert "text" in seen_columns[PromptType.document]
    assert "image" not in seen_columns[PromptType.document]

    # index/search must filter using the prompt type actually passed in, not a
    # hardcoded one: overriding document_prompt_type to the query prompt type must
    # apply the query-side selection (image), not the hardcoded document-side one
    # (text). The mock below skips the real index(), so a placeholder "image" value
    # is enough.
    overridden_columns = {}
    model.index = lambda corpus, **kwargs: overridden_columns.update(
        columns=set(corpus.column_names)
    )
    wrapper.index(
        Dataset.from_dict({"id": ["d1"], "text": ["doc"], "image": [0]}),
        task_metadata=TASK_METADATA,
        hf_split="test",
        hf_subset="default",
        encode_kwargs={},
        num_proc=None,
        document_prompt_type=PromptType.query,
    )

    assert "image" in overridden_columns["columns"]
    assert "text" not in overridden_columns["columns"]
