"""Convert the pinned 2M-Belebele passage columns into local reranking data."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import wave
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyarrow import ListScalar
    from pyarrow.parquet import ParquetFile

    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData


SOURCE_REPO = "facebook/2M-Belebele"
SOURCE_REVISION = "1355a3bf763d9b3d3862ad0ce7d157819576fbf4"
SOURCE_SIZES = {"eng_Latn": 5_241_023_795, "swh_Latn": 6_739_243_747}
SAMPLE_RATE = 16_000
ANSWER_COLUMNS = tuple(f"mc_answer{i}" for i in range(1, 5))
TEXT_COLUMNS = (
    "flores_passage",
    "flores_sentences",
    "question",
    "correct_answer_num",
    *ANSWER_COLUMNS,
)
MIN_PASSAGE_SECONDS = 1
MAX_PASSAGE_SECONDS = 180


ATTRIBUTION = f"""# 2M-Belebele passage listening data

Adapted from Meta's [2M-Belebele](https://huggingface.co/datasets/{SOURCE_REPO}/tree/{SOURCE_REVISION})
by Costa-Jussa et al. ([Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.569/)).
The adaptation is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The release includes recordings by Meta and recordings from
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al.,
[2022](https://arxiv.org/abs/2205.12446), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
Passages and question/answer text come from FLORES-200 and Belebele, both CC BY-SA 4.0.

This adaptation selects the first human take per passage sentence, concatenates them
in source order at 16 kHz, and excludes rows with identical choices after
trimming and case-folding. It retains the original question and answer strings.
"""

logger = logging.getLogger(__name__)


def cache_root() -> Path:
    override = os.environ.get("MTEB_BELEBELE_AUDIO_DATA")
    if override:
        return Path(override).expanduser().resolve()
    mteb_cache = Path(os.environ.get("MTEB_CACHE") or Path.home() / ".cache" / "mteb")
    return mteb_cache / "datasets" / "2M-Belebele" / SOURCE_REVISION


def _text_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_passage(segments: ListScalar, path: Path) -> tuple[float, Counter[int]]:
    import numpy as np
    from scipy.signal import resample_poly

    clips = []
    rates: Counter[int] = Counter()
    for sentence_takes in segments.values:
        recording = sentence_takes.values[0]["audio"]
        rate = recording["sampling_rate"].as_py()
        samples = (
            recording["wav"].values.to_numpy(zero_copy_only=False).astype(np.float32)
        )
        if (
            not isinstance(rate, int)
            or rate <= 0
            or samples.size == 0
            or not np.isfinite(samples).all()
            or not samples.any()
        ):
            raise ValueError(f"Invalid sentence waveform for {path.stem}")
        rates[rate] += 1
        if rate != SAMPLE_RATE:
            divisor = math.gcd(rate, SAMPLE_RATE)
            samples = resample_poly(samples, SAMPLE_RATE // divisor, rate // divisor)
        clips.append(samples)

    waveform = np.concatenate(clips)
    duration = waveform.size / SAMPLE_RATE
    if not MIN_PASSAGE_SECONDS <= duration <= MAX_PASSAGE_SECONDS:
        raise ValueError(
            f"Unexpected passage duration for {path.stem}: {duration:.2f}s"
        )
    pcm = np.rint(np.clip(waveform, -1, 32767 / 32768) * 32768).astype("<i2")
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        audio.writeframes(pcm.tobytes())
    return duration, rates


def _source_rows(
    source: ParquetFile, subset: str
) -> Iterator[tuple[dict[str, Any], ListScalar]]:
    for group in range(source.num_row_groups):
        logger.info(
            "Reading %s passage audio (row group %d/%d)",
            subset,
            group + 1,
            source.num_row_groups,
        )
        for batch in source.iter_batches(
            row_groups=[group],
            batch_size=4,
            columns=[*TEXT_COLUMNS, "audio_segments"],
            use_threads=False,
        ):
            yield from zip(
                batch.select(TEXT_COLUMNS).to_pylist(),
                batch["audio_segments"],
                strict=True,
            )


def _question_answers(
    row: dict[str, Any], query_id: str
) -> tuple[list[str], int, bool]:
    options = [row[column] for column in ANSWER_COLUMNS]
    normalized = {option.strip().casefold() for option in options}
    gold = int(row["correct_answer_num"])
    if not 1 <= gold <= len(options) or "" in normalized or not row["question"].strip():
        raise ValueError(f"Invalid question or answer for {query_id}")
    return options, gold, len(normalized) != len(options)


def convert_subset(source: ParquetFile, subset: str, output: Path) -> dict[str, Any]:
    """Convert one source Parquet, reading passage audio and QA text only."""
    (output / "passages").mkdir()
    answers: dict[str, str] = {}
    questions = []
    passage_sentences: dict[str, list[str]] = {}
    durations = {}
    sampling_rates: Counter[int] = Counter()
    duplicate_choices = []

    for row_index, (row, segments) in enumerate(_source_rows(source, subset)):
        query_id = f"{subset}-{row_index:04d}"
        sentences = row["flores_sentences"]
        if (
            not sentences
            or not segments.is_valid
            or len(segments.values) != len(sentences)
            or any(
                not takes.is_valid or len(takes.values) == 0
                for takes in segments.values
            )
        ):
            raise ValueError(f"Incomplete passage audio for {query_id}")
        options, gold, has_duplicate_choices = _question_answers(row, query_id)
        if has_duplicate_choices:
            duplicate_choices.append(row_index)
            continue

        passage_id = _text_id(row["flores_passage"])
        if passage_id not in passage_sentences:
            passage_sentences[passage_id] = sentences
            durations[passage_id], rates = _write_passage(
                segments, output / "passages" / f"{passage_id}.wav"
            )
            sampling_rates.update(rates)
        elif passage_sentences[passage_id] != sentences:
            raise ValueError(f"Conflicting sentence lists for {query_id}")

        option_ids = [_text_id(option) for option in options]
        answers.update(zip(option_ids, options, strict=True))
        questions.append(
            {
                "id": query_id,
                "text": row["question"],
                "passage_id": passage_id,
                "candidates": option_ids,
                "gold": option_ids[gold - 1],
            }
        )

    audit = {
        "source_repo": SOURCE_REPO,
        "source_revision": SOURCE_REVISION,
        "subset": subset,
        "source_rows": len(questions) + len(duplicate_choices),
        "complete_recording_rows": len(questions) + len(duplicate_choices),
        "duplicate_choice_rows": duplicate_choices,
        "num_questions": len(questions),
        "num_passages": len(durations),
        "num_unique_answers": len(answers),
        "source_sampling_rates": dict(sorted(sampling_rates.items())),
        "passage_durations_seconds": durations,
    }
    (output / "README.md").write_text(ATTRIBUTION, encoding="utf-8")
    (output / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    (output / "data.json").write_text(
        json.dumps({"questions": questions, "answers": answers}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    return audit


def prepare_subset(root: Path, subset: str) -> Path:
    """Build and reuse the selected language's cache from the pinned source."""
    from filelock import FileLock

    output = root / subset
    if (output / "data.json").is_file():
        return output

    from fsspec.implementations.http import HTTPFileSystem
    from huggingface_hub import hf_hub_url
    from huggingface_hub.constants import HF_HUB_OFFLINE
    from pyarrow.parquet import ParquetFile

    if HF_HUB_OFFLINE:
        raise FileNotFoundError(f"Missing converted 2M-Belebele subset at {output}")

    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / f"{subset}.lock")):
        if (output / "data.json").is_file():
            return output
        url = hf_hub_url(
            SOURCE_REPO,
            filename=f"data/lang={subset}/{subset}.parquet",
            repo_type="dataset",
            revision=SOURCE_REVISION,
        )
        logger.info("Preparing %s from pinned source %s", subset, url)
        fs = HTTPFileSystem(client_kwargs={"trust_env": True})
        with (
            TemporaryDirectory(dir=root, prefix=f".{subset}-") as staging,
            fs.open(url, size=SOURCE_SIZES[subset], cache_type="none") as source,
        ):
            staging_path = Path(staging)
            audit = convert_subset(ParquetFile(source), subset, staging_path)
            observed = (
                audit["source_rows"],
                audit["num_questions"],
                audit["num_passages"],
            )
            if observed != (900, 898, 488):
                raise ValueError(
                    f"{subset}: expected 900 source rows, 898 questions and 488 passages, got {observed}"
                )
            staging_path.rename(output)
    return output


def load_subset(directory: Path) -> RetrievalSplitData:
    from datasets import Audio, Dataset, Features, Value

    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData

    data = json.loads((directory / "data.json").read_text(encoding="utf-8"))
    answers = data["answers"]
    questions = data["questions"]
    queries = Dataset.from_dict(
        {
            "id": [row["id"] for row in questions],
            "text": [row["text"] for row in questions],
            "audio": [
                str(directory / "passages" / f"{row['passage_id']}.wav")
                for row in questions
            ],
        },
        features=Features(
            {
                "id": Value("string"),
                "text": Value("string"),
                "audio": Audio(sampling_rate=SAMPLE_RATE),
            }
        ),
    )
    return RetrievalSplitData(
        corpus=Dataset.from_dict({"id": list(answers), "text": list(answers.values())}),
        queries=queries,
        relevant_docs={row["id"]: {row["gold"]: 1} for row in questions},
        top_ranked={row["id"]: row["candidates"] for row in questions},
    )
