from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_DATASET_PATH = "vnahata/AfriMCQA-multiple-choice"
_DATASET_REVISION = "3ed9383894a3ff0261af4097d1e4e9d593868f1d"
_SPOKEN_PATH = "vnahata/AfriMCQA-spoken-multiple-choice"
_SPOKEN_REVISION = "29d2708d01fed101a0a386e96981717df0ce5167"

_LANGUAGES = {
    "twi": ["twi-Latn"],
    "amh": ["amh-Ethi"],
    "nya": ["nya-Latn"],
    "hau": ["hau-Latn"],
    "ibo": ["ibo-Latn"],
    "kik": ["kik-Latn"],
    "kin": ["kin-Latn"],
    "lin": ["lin-Latn"],
    "lug": ["lug-Latn"],
    # Afri-MCQA's Oromo is the West Central variety, so `gaz` rather than the `orm`
    # macrolanguage
    "orm": ["gaz-Latn"],
    "sot": ["sot-Latn"],
    "tsn": ["tsn-Latn"],
    "som": ["som-Latn"],
    "tir": ["tir-Ethi"],
    "yor": ["yor-Latn"],
    "zul": ["zul-Latn"],
}


_BIBTEX = r"""
@inproceedings{tonja_afri-mcqa_2026,
  author = {Tonja, Atnafu Lambebo and Anand, Srija and Villa-Cueva, Emilio and Azime, Israel Abebe and Alabi, Jesujoba Oluwadara and Mohamed, Muhidin A. and Yadeta, Debela Desalegn and Abadi, Negasi Haile and Oppong, Abigail and Obiefuna, Nnaemeka Casmir and Abdulmumin, Idris and Etori, Naome A},
  title = {{Afri-MCQA}: Multimodal Cultural Question Answering for {African} Languages},
  year = {2026},
}
"""


def _load(
    task: AbsTaskRetrieval,
    path: str,
    revision: str,
    configs: dict[str, str],
    query_columns: list[str],
    variant: str | None = None,
) -> None:
    """Shared loader: each question is ranked against its own options only.

    `variant` picks the `native_*` or `eng_*` columns of the spoken set, keeping only the
    rows where that variant exists.
    """
    if task.data_loaded:
        return

    split = task.metadata.eval_splits[0]
    task.dataset = {}
    for subset in task.hf_subsets:
        config = configs[subset]
        rows = load_dataset(path, config, revision=revision, split=split)
        candidates, answer = "candidates", "answer"
        if variant is not None:
            candidates, answer = f"{variant}_candidates", f"{variant}_answer"
            rows = rows.filter(lambda a: a is not None, input_columns=[answer])
            rows = rows.rename_column(f"{variant}_audio", "audio")
        queries = rows.select_columns(query_columns)

        corpus_rows: list[dict] = []
        relevant_docs: dict[str, dict[str, int]] = {}
        top_ranked: dict[str, list[str]] = {}
        # Candidates are read without the media columns so that scanning the options
        # does not decode a photograph or a recording for every row.
        for row in rows.select_columns(["id", candidates, answer]):
            qid = row["id"]
            top_ranked[qid] = []
            for j, candidate in enumerate(row[candidates]):
                doc_id = f"{qid}_c{j}"
                corpus_rows.append({"id": doc_id, "text": candidate})
                top_ranked[qid].append(doc_id)
                if candidate == row[answer]:
                    relevant_docs[qid] = {doc_id: 1}

        task.dataset[subset] = {
            split: RetrievalSplitData(
                queries=queries,
                corpus=Dataset.from_list(corpus_rows),
                relevant_docs=relevant_docs,
                top_ranked=top_ranked,
            )
        }
    task.data_loaded = True


class AfriMCQAVisionCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQAVisionCentricQA",
        description=(
            "Culturally grounded multiple choice questions about photographs, written by "
            "native speakers of 16 African languages. Given a photograph and a question "
            "about it in the native language, pick the correct answer from that "
            "question's own options. Every multiple choice task in `mteb` is currently "
            "English only, so this is the first multilingual one. #5356 added a2i/i2a "
            "retrieval over the same source; this is the QA formulation. Built from the "
            "official dev split, the only one where the answer is labelled, since the "
            "test split ships the four options already shuffled with no key. Options are "
            "shuffled by a hash of the question, because the source lists the correct "
            "answer first in every row. Questions with no photograph, questions listing "
            "their own answer among their distractors, and repeats are dropped. "
            "Construction script: scripts/data/afri_mcqa_multiple_choice/create_data.py."
        ),
        reference="https://arxiv.org/abs/2601.05699",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="VisionCentricQA",
        category="it2t",
        modalities=["image", "text"],
        eval_splits=["dev"],
        eval_langs=_LANGUAGES,
        main_score="accuracy",
        date=("2025-01-01", "2026-01-15"),
        domains=["Scene"],
        task_subtypes=["Question answering"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="created",
        prompt={"query": "Answer this question about the image."},
        bibtex_citation=_BIBTEX,
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load(
            self,
            _DATASET_PATH,
            _DATASET_REVISION,
            {lang: lang for lang in _LANGUAGES},
            ["id", "text", "image"],
        )


_SPOKEN_CONSTRUCTION = (
    "The written question is left out of the query, so the model has to understand the "
    "recording; with it this would be AfriMCQAVisionCentricQA. Built from the official "
    "dev split, the only one with an answer key. Options are shuffled by a hash of the "
    "question, because the source lists the correct answer first. Rows missing their "
    "photograph, recording, answer or distractors, rows listing their answer among their "
    "own distractors, and repeats of the same question about the same photograph are "
    "dropped. Recordings are kept as the source ships them. Construction script: "
    "scripts/data/afri_mcqa_spoken_multiple_choice/create_data.py."
)

# Languages whose speakers also recorded the questions in English; Sesotho and Zulu
# did not.
_ENG_SUBSETS = [lang for lang in _LANGUAGES if lang not in {"sot", "zul"}]

_SPOKEN_COMMON: dict[str, Any] = {
    "reference": "https://arxiv.org/abs/2601.05699",
    "dataset": {"path": _SPOKEN_PATH, "revision": _SPOKEN_REVISION},
    "type": "VisionCentricQA",
    "category": "ia2t",
    "modalities": ["image", "audio", "text"],
    "eval_splits": ["dev"],
    "main_score": "accuracy",
    "date": ("2025-01-01", "2026-01-15"),
    "domains": ["Scene", "Spoken"],
    "task_subtypes": ["Question answering"],
    "license": "cc-by-nc-4.0",
    "annotations_creators": "human-annotated",
    "dialect": [],
    "sample_creation": "created",
    "prompt": {"query": "Answer the spoken question about the image."},
    "bibtex_citation": _BIBTEX,
    "is_beta": True,
}


class AfriMCQASpokenVisionCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQASpokenVisionCentricQA",
        description=(
            "Culturally grounded multiple choice questions about photographs in 16 "
            "African languages, asked aloud. Native speakers recorded each question in "
            "their own language, so the query is the photograph plus a real human "
            "recording of the question, and the target is the correct answer among that "
            f"question's own options, written in the same language. {_SPOKEN_CONSTRUCTION}"
        ),
        eval_langs=_LANGUAGES,
        **_SPOKEN_COMMON,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load(
            self,
            _SPOKEN_PATH,
            _SPOKEN_REVISION,
            {lang: lang for lang in _LANGUAGES},
            ["id", "image", "audio"],
            variant="native",
        )


class AfriMCQASpokenEngVisionCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQASpokenEngVisionCentricQA",
        description=(
            "Culturally grounded multiple choice questions about photographs from 16 "
            "African language communities, asked aloud in English by the same native "
            "speakers who wrote them. The query is the photograph plus the English "
            "recording, which carries each speaker's own accent, and the target is the "
            "correct English answer among that question's own options. Subsets are named "
            "for the speakers' language; only languages that recorded English are "
            f"included. {_SPOKEN_CONSTRUCTION}"
        ),
        eval_langs={lang: ["eng-Latn"] for lang in _ENG_SUBSETS},
        **_SPOKEN_COMMON,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        _load(
            self,
            _SPOKEN_PATH,
            _SPOKEN_REVISION,
            {lang: lang for lang in _ENG_SUBSETS},
            ["id", "image", "audio"],
            variant="eng",
        )
