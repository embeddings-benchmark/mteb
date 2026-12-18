from __future__ import annotations

import hashlib
from collections import Counter
from typing import Any, ClassVar

from datasets import Audio, Dataset, DatasetDict
from huggingface_hub import hf_hub_download

from mteb.abstasks.classification import AbsTaskClassification
from mteb.abstasks.task_metadata import TaskMetadata

_BIBTEX = r"""
@inproceedings{christop_cameo_2026,
  author = {Christop, Iwona and Czajka, Maciej},
  booktitle = {ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  doi = {10.1109/icassp55912.2026.11461331},
  month = {May},
  pages = {19457–19461},
  publisher = {IEEE},
  title = {CAMEO: Collection of Multilingual Emotional Speech Corpora},
  url = {https://doi.org/10.1109/icassp55912.2026.11461331},
  year = {2026},
}
"""


class CAMEOEmotionClassification(AbsTaskClassification):
    input_column_name: ClassVar[str] = "audio"
    samples_per_label: int = 16
    n_experiments: int = 5

    metadata = TaskMetadata(
        name="CAMEOEmotionClassification",
        description=(
            "Speech emotion recognition across Bengali, English, French, Italian and "
            "Polish, drawn from the CAMEO collection of emotional speech corpora. Every "
            "audio emotion task in mteb is monolingual, so this scores whether an encoder "
            "hears affect independently of the language being spoken. Only the six "
            "emotions common to all five languages are kept, so subsets share a label set. "
            "The source names its splits after the constituent corpora rather than train "
            "and test, so the split here is by speaker, with no speaker in both sides, "
            "since emotion rides on the voice and a shared speaker would let a model match "
            "timbre instead. German, Russian and Spanish are excluded for having one "
            "speaker or none identified, and CREMA-D and RAVDESS are excluded because mteb "
            "already evaluates both separately. Construction script: "
            "scripts/data/cameo_emotion/create_data.py."
        ),
        reference="https://doi.org/10.1109/icassp55912.2026.11461331",
        dataset={
            "path": "vnahata/CAMEO-emotion-classification",
            "revision": "a8abf264b656456c255e2435ef5103f6a04525e0",
        },
        type="AudioClassification",
        category="a2c",
        modalities=["audio"],
        eval_splits=["test"],
        eval_langs={
            "ben": ["ben-Beng"],
            "eng": ["eng-Latn"],
            "fra": ["fra-Latn"],
            "ita": ["ita-Latn"],
            "pol": ["pol-Latn"],
        },
        main_score="accuracy",
        date=("2023-01-01", "2025-05-16"),
        domains=["Spoken"],
        task_subtypes=["Emotion classification"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        is_beta=True,
        superseded_by="CAMEOEmotionClassification.v2",
    )


_SOURCE_REV = "38e9e968deb4636377e76b28bbb2062f92b898ab"
_EMOTIONS = ("anger", "fear", "happiness", "neutral", "sadness", "surprise")
_CAP = 1500


def _sample_split(source: Dataset, rows: list[int], labels: dict[int, int]) -> Dataset:
    # The source is grouped by emotion. A prefix drops entire classes in Italian.
    groups = [
        [i for i in rows if labels[i] == label] for label in range(len(_EMOTIONS))
    ]
    if len(rows) < _CAP or not all(groups):
        raise ValueError("Expected all six emotions and at least 1,500 Italian clips")

    # Preserve the untruncated class proportions with largest-remainder rounding.
    quotas, remainders = zip(
        *(divmod(len(g) * _CAP, len(rows)) for g in groups), strict=True
    )
    by_remainder = sorted(range(len(groups)), key=lambda i: -remainders[i])
    extra = set(by_remainder[: _CAP - sum(quotas)])

    def key(i: int) -> bytes:
        return hashlib.sha256(f"{_SOURCE_REV}/emozionalmente/{i}".encode()).digest()

    chosen = [
        i
        for label, group in enumerate(groups)
        for i in sorted(group, key=key)[: quotas[label] + (label in extra)]
    ]
    if len({labels[i] for i in chosen}) != len(_EMOTIONS):
        raise ValueError("Italian subsampling lost an emotion")
    chosen.sort(key=key)
    return (
        source.select(chosen)
        .select_columns(["audio"])
        .add_column("label", [labels[i] for i in chosen])
        .cast_column("audio", Audio(sampling_rate=16000))
    )


def _italian_splits() -> DatasetDict:
    path = hf_hub_download(
        "amu-cai/CAMEO",
        "data/emozionalmente-00000-of-00001.parquet",
        repo_type="dataset",
        revision=_SOURCE_REV,
    )
    source = Dataset.from_parquet(
        path, columns=["speaker_id", "language", "emotion", "audio"]
    )
    speakers = list(source["speaker_id"])
    labels = {
        i: _EMOTIONS.index(emotion)
        for i, (lang, emotion) in enumerate(
            zip(source["language"], source["emotion"], strict=True)
        )
        if lang == "Italian" and emotion in _EMOTIONS
    }
    # Match scripts/data/cameo_emotion/create_data.py before its 1,500-row cap.
    counts = Counter(speakers[i] for i in labels)
    if not all(counts):
        raise ValueError("Missing speaker ID in the Italian subset")
    test_speakers = set()
    taken = 0
    for speaker in sorted(counts, key=lambda s: (-counts[s], s)):
        if taken >= 0.35 * len(labels):
            break
        test_speakers.add(speaker)
        taken += counts[speaker]
    return DatasetDict(
        {
            split: _sample_split(
                source,
                [
                    i
                    for i in labels
                    if (speakers[i] in test_speakers) == (split == "test")
                ],
                labels,
            )
            for split in ("train", "test")
        }
    )


class CAMEOEmotionClassificationV2(CAMEOEmotionClassification):
    metadata = CAMEOEmotionClassification.metadata.model_copy(
        update={
            "name": "CAMEOEmotionClassification.v2",
            "description": CAMEOEmotionClassification.metadata.description
            + " Version 2 rebuilds only Italian from the emozionalmente split of "
            "amu-cai/CAMEO. It uses the source recordings resampled to 16 kHz, keeps "
            "the speaker partition and samples 1,500 clips per split "
            "in proportion to each emotion's frequency before truncation. Both splits "
            "now contain all six emotions.",
            "adapted_from": ["CAMEOEmotionClassification"],
            "superseded_by": None,
        }
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.dataset is not None and "ita" in self.dataset:
            self.dataset["ita"] = _italian_splits()
