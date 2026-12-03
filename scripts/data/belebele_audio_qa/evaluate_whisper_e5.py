"""Reproduce the 2M-Belebele Whisper and E5 baseline through MTEB."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast

import numpy as np
import torch
from filelock import FileLock
from huggingface_hub import snapshot_download
from scipy.io import wavfile
from sentence_transformers import SentenceTransformer

import mteb
from mteb.models.abs_encoder import AbsEncoder
from mteb.tasks.reranking.multilingual._belebele_audio_data import (
    SAMPLE_RATE,
    SOURCE_REVISION,
)
from mteb.types import PromptType
from scripts.data.belebele_audio_qa.evaluate import CONDITIONS, _paths, _set_condition

if TYPE_CHECKING:
    from datasets import Dataset
    from torch.utils.data import DataLoader

    from mteb.abstasks.retrieval import AbsTaskRetrieval
    from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
    from mteb.abstasks.task_metadata import TaskMetadata

TASK = "BelebeleAT2TReranking"
ASR_ID = "mlx-community/whisper-large-v3-turbo"
ASR_REVISION = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
E5_ID = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
LANGUAGES = {"eng_Latn": "en", "swh_Latn": "sw"}
SEED = 2026
BATCH_SIZE = 64


class _Transcript(TypedDict):
    seconds: float
    text: str


class _WhisperE5Encoder(AbsEncoder):
    def __init__(
        self, text_device: str, transcripts: dict[str, dict[str, _Transcript]]
    ) -> None:
        self._transcripts = transcripts
        self._encoder = SentenceTransformer(
            E5_ID, revision=E5_REVISION, device=text_device
        )
        self.mteb_model_meta = mteb.get_model_meta(E5_ID).model_copy(
            update={
                "name": "local/whisper-large-v3-turbo-plus-multilingual-e5-small",
                "revision": f"{ASR_REVISION[:12]}+{E5_REVISION[:12]}",
                "modalities": ["text", "audio"],
                "use_instructions": False,
                "loader": None,
            }
        )

    def _query_texts(self, queries: Dataset, subset: str) -> list[str]:
        questions = ["query: " + text for text in queries["text"]]
        if "audio" not in queries.features:
            return questions
        transcripts = self._transcripts[subset]
        return [
            question + "\n" + transcripts[Path(path).name]["text"]
            for question, path in zip(questions, _paths(queries), strict=True)
        ]

    def encode(
        self,
        inputs: DataLoader,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        dataset = cast("Dataset", inputs.dataset)
        texts = (
            ["passage: " + text for text in dataset["text"]]
            if prompt_type == PromptType.document
            else self._query_texts(dataset, hf_subset)
        )
        return self._encoder.encode(
            texts,
            prompt="",
            batch_size=kwargs.get("batch_size", BATCH_SIZE),
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def truncation(self, queries: Dataset, subset: str) -> dict[str, int]:
        limit = self._encoder.max_seq_length
        lengths = self._encoder.tokenizer(
            self._query_texts(queries, subset),
            truncation=False,
            add_special_tokens=True,
            return_length=True,
        )["length"]
        return {
            "max_tokens": limit,
            "max_input_tokens": max(lengths),
            "queries_truncated": sum(length > limit for length in lengths),
        }


def _select_passages(split: RetrievalSplitData, limit: int | None) -> list[str]:
    queries = split["queries"]
    query_paths = _paths(queries)
    passages = sorted(set(query_paths))
    if limit is None:
        return passages
    if not 2 <= limit <= len(passages):
        raise ValueError(f"Passages per language must be between 2 and {len(passages)}")

    indices = np.random.default_rng(SEED).choice(
        len(passages), size=limit, replace=False
    )
    selected = {passages[i] for i in indices}
    queries = queries.select(
        [i for i, path in enumerate(query_paths) if path in selected]
    )
    split["queries"] = queries
    qrels = split["relevant_docs"]
    rankings = split["top_ranked"]
    if rankings is None:
        raise ValueError("Expected a candidate list for every question")
    split["relevant_docs"] = {qid: qrels[qid] for qid in queries["id"]}
    split["top_ranked"] = {qid: rankings[qid] for qid in queries["id"]}
    candidates = {doc for qid in queries["id"] for doc in rankings[qid]}
    corpus = split["corpus"]
    split["corpus"] = corpus.select(
        [i for i, doc in enumerate(corpus["id"]) if doc in candidates]
    )
    return sorted(selected)


def _transcribe_passage(path: str, language: str, checkpoint: str) -> _Transcript:
    import mlx_whisper

    rate, samples = wavfile.read(path)
    if rate != SAMPLE_RATE or samples.dtype != np.int16 or samples.ndim != 1:
        raise ValueError(f"Expected a mono {SAMPLE_RATE} Hz PCM16 WAV: {path}")
    audio = samples.astype(np.float32) / 32768
    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=checkpoint,
        language=language,
        task="transcribe",
        temperature=0.0,
        condition_on_previous_text=False,
        verbose=None,
    )
    return {"seconds": len(audio) / rate, "text": result["text"].strip()}


def _transcribe_passages(
    passages: list[str], subset: str, checkpoint: str, cache: Path
) -> dict[str, _Transcript]:
    saved: dict[str, _Transcript] = (
        json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    )
    for index, path in enumerate(passages, 1):
        name = Path(path).name
        if name in saved:
            continue
        saved[name] = _transcribe_passage(path, LANGUAGES[subset], checkpoint)
        temporary = cache.with_suffix(".tmp")
        temporary.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        temporary.replace(cache)
        if index == 1 or index % 20 == 0 or index == len(passages):
            print(f"{subset}: transcribed passage {index}/{len(passages)}", flush=True)
    return {Path(path).name: saved[Path(path).name] for path in passages}


def _run(output_dir: Path, text_device: str, passages_per_language: int | None) -> None:
    torch.set_num_threads(4)
    cache_dir = output_dir / "transcripts" / SOURCE_REVISION / ASR_REVISION
    cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = snapshot_download(
        ASR_ID, revision=ASR_REVISION, allow_patterns=["config.json", "*.safetensors"]
    )
    task = cast("AbsTaskRetrieval", mteb.get_task(TASK))
    task.load_data()
    transcripts = {}
    audit = {}
    for subset in LANGUAGES:
        split = task.dataset[subset]["test"]
        passages = _select_passages(split, passages_per_language)
        records = _transcribe_passages(
            passages, subset, checkpoint, cache_dir / f"{subset}.json"
        )
        transcripts[subset] = records
        audit[subset] = {
            "passages": len(records),
            "queries": len(split["queries"]),
            "audio_seconds": sum(record["seconds"] for record in records.values()),
            "empty_transcriptions": sum(
                not record["text"] for record in records.values()
            ),
        }
    print("ASR audit", audit, flush=True)

    model = _WhisperE5Encoder(text_device, transcripts)
    run_name = "full" if passages_per_language is None else "pilot"
    runs: dict[str, Any] = {}
    report = {
        "source_revision": SOURCE_REVISION,
        "speech_model": ASR_ID,
        "speech_revision": ASR_REVISION,
        "embedding_model": E5_ID,
        "embedding_revision": E5_REVISION,
        "shuffle_seed": SEED,
        "chance": 0.25,
        "asr": audit,
        "runs": runs,
    }
    for condition in CONDITIONS:
        task = cast("AbsTaskRetrieval", mteb.get_task(TASK))
        task.load_data()
        truncation = {}
        for subset in LANGUAGES:
            split = task.dataset[subset]["test"]
            _select_passages(split, passages_per_language)
            _set_condition(split, condition, SEED)
            truncation[subset] = model.truncation(split["queries"], subset)
        result = mteb.evaluate(
            model,
            task,
            cache=None,
            co2_tracker=False,
            show_progress_bar=False,
            encode_kwargs={"batch_size": BATCH_SIZE, "show_progress_bar": False},
            prediction_folder=output_dir / run_name / condition,
        )[0]
        accuracy = {
            score["hf_subset"]: score["accuracy"] for score in result.scores["test"]
        }
        runs[condition] = {
            "accuracy": accuracy,
            "truncation": truncation,
            "mteb_result": result.model_dump(mode="json"),
        }
        (output_dir / f"{run_name}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(condition, accuracy, truncation, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--text-device", default="mps", help="Device for multilingual E5"
    )
    parser.add_argument(
        "--passages-per-language",
        type=int,
        help="Evaluate a seeded sample of at least two passages per language",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir / ".run.lock")):
        _run(args.output_dir, args.text_device, args.passages_per_language)


if __name__ == "__main__":
    main()
