from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import TYPE_CHECKING, Any, cast

from datasets import Audio, Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.models import EncoderProtocol, SearchProtocol
from mteb.timing import TimingStack
from mteb.types import PromptType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.utils.data import DataLoader

    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
    from mteb.models import MTEBModels
    from mteb.types import Array, BatchedInput, ScoresDict

_OPEN_RECORDING_LICENSE = re.compile(
    r"https?://creativecommons\.org/licenses/(?:by|by-sa)/(?:1\.0|2\.[05]|3\.0|4\.0)(?:/[a-z]{2})?/?"
)
_OPTION_COLUMNS = ("answer", "distractor_1", "distractor_2", "distractor_3")
_MISSING_OPTION_KEYS = {"", "nan", "null", "n/a", "<na>"}
_EXCLUDED_QUESTION = "q212_336086"


def _has_open_recording_license(url: str) -> bool:
    return _OPEN_RECORDING_LICENSE.fullmatch(url) is not None


def _query_id(source_id: str) -> str:
    return hashlib.sha256(f"HumMusQA:{source_id}".encode()).hexdigest()


def _validate_options(source_id: str, options: Sequence[str]) -> None:
    keys = {
        " ".join(unicodedata.normalize("NFKC", text or "").casefold().split())
        for text in options
    }
    if keys & _MISSING_OPTION_KEYS:
        raise ValueError(f"Missing or placeholder answer option for {source_id}")
    if len(keys) != len(_OPTION_COLUMNS):
        raise ValueError(f"Duplicate answer options for {source_id}")


def _build_reranking_split(source: Dataset) -> RetrievalSplitData:
    source = source.cast_column("audio", Audio(decode=False))
    question_rows = source.select_columns(
        ["identifier", "question", "song_license_url", *_OPTION_COLUMNS]
    )
    audio_rows = source.select_columns(["audio"])
    queries = []
    documents: dict[str, str] = {}
    relevant_docs: dict[str, dict[str, int]] = {}
    top_ranked: dict[str, list[str]] = {}
    for index, row in enumerate(question_rows):
        if not _has_open_recording_license(row["song_license_url"]):
            continue
        source_id = row["identifier"]
        if source_id == _EXCLUDED_QUESTION:
            # Zenodo left Distractor 3 blank; the pinned Hub export has "nan".
            continue

        options = [row[column] for column in _OPTION_COLUMNS]
        _validate_options(source_id, options)
        query_id = _query_id(source_id)
        if query_id in relevant_docs:
            raise ValueError(f"Duplicate question ID {source_id}")
        audio_bytes = audio_rows[index]["audio"]["bytes"]
        if not audio_bytes:
            raise ValueError(f"Missing embedded audio for {source_id}")
        queries.append(
            {
                "id": query_id,
                "text": row["question"],
                "audio": {"bytes": audio_bytes, "path": None},
            }
        )

        option_ids = [hashlib.sha256(text.encode()).hexdigest() for text in options]
        documents.update(zip(option_ids, options, strict=True))
        relevant_docs[query_id] = {option_ids[0]: 1}
        # The source puts the gold option first. Hash the query and each option ID
        # so that neither candidate order nor candidate IDs encode the gold slot.
        top_ranked[query_id] = sorted(
            option_ids,
            key=lambda doc_id: hashlib.sha256(f"{query_id}:{doc_id}".encode()).digest(),
        )

    return {
        # Cast the embedded bytes after building the Arrow table. Older Datasets
        # versions require SoundFile even to encode an existing MP3 byte string.
        "queries": Dataset.from_list(queries).cast_column("audio", Audio()),
        "corpus": Dataset.from_list(
            [{"id": doc_id, "text": documents[doc_id]} for doc_id in sorted(documents)]
        ),
        "relevant_docs": relevant_docs,
        "top_ranked": top_ranked,
    }


class _HumMusQAEncoder:
    """Keep query IDs in the evaluator and pass only the listening input to the encoder."""

    def __init__(self, encoder: EncoderProtocol) -> None:
        self.encoder = encoder
        self.mteb_model_meta = encoder.mteb_model_meta
        self.similarity = encoder.similarity
        self.similarity_pairwise = encoder.similarity_pairwise

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        if prompt_type == PromptType.query:
            from torch.utils.data import DataLoader

            queries = cast("Dataset", inputs.dataset)
            inputs = DataLoader(
                queries.remove_columns("id"),
                batch_size=inputs.batch_size,
                collate_fn=inputs.collate_fn,
                num_workers=inputs.num_workers,
            )
        return self.encoder.encode(inputs, prompt_type=prompt_type, **kwargs)


class HumMusQAAT2TReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="HumMusQAAT2TReranking",
        description=(
            "Rank the four original text answers to an expert-written listening "
            "question given the authors' released music excerpt. Uses 82 English "
            "questions on CC BY and CC BY-SA recordings. The annotations are CC BY "
            "4.0. Recording licenses and attribution are track-specific and "
            "listed in https://zenodo.org/records/18462524."
        ),
        reference="https://aclanthology.org/2026.nlp4musa-1.9/",
        dataset={
            "path": "mtg-upf/HumMusQA",
            "revision": "ca7bad071bde0b27e55eca050f2e88b49ae01f56",
        },
        type="Any2AnyReranking",
        category="at2t",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2026-02-02", "2026-02-02"),
        domains=["Music"],
        task_subtypes=["Question answering"],
        license="multiple",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@inproceedings{weck-etal-2026-hummusqa,
  title = {{H}um{M}us{QA}: A Human-written Music Understanding {QA} Benchmark Dataset},
  author = {Weck, Benno and Puentes, Pablo and Poltronieri, Andrea and Prabhu, Satyajeet and Bogdanov, Dmitry},
  booktitle = {Proceedings of the 4th Workshop on NLP for Music and Audio (NLP4MusA 2026)},
  year = {2026},
  pages = {58--67},
  url = {https://aclanthology.org/2026.nlp4musa-1.9/},
  doi = {10.18653/v1/2026.nlp4musa-1.9},
}
""",
        is_public=True,
    )

    def _load_source(self, num_proc: int | None) -> Dataset:
        return load_dataset(
            **self.metadata.dataset,
            split="test",
            num_proc=num_proc,
        )

    def load_data(
        self,
        num_proc: int | None = None,
        *,
        timer: TimingStack | None = None,
        **kwargs: Any,
    ) -> None:
        if self.data_loaded:
            return

        timer = timer or TimingStack()
        with timer("Data loading", log_message=f"Loading {self.metadata.name}..."):
            source = self._load_source(num_proc)
        with timer("Dataset transform"):
            self.dataset = {"default": {"test": _build_reranking_split(source)}}
        self.data_loaded = True

    def _evaluate_subset(
        self,
        model: MTEBModels,
        data_split: RetrievalSplitData,
        **kwargs: Any,
    ) -> ScoresDict:
        if isinstance(model, EncoderProtocol) and not isinstance(model, SearchProtocol):
            model = _HumMusQAEncoder(model)
        return super()._evaluate_subset(model, data_split, **kwargs)
