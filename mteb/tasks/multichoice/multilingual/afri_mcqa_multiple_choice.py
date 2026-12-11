from __future__ import annotations

from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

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

# Sesotho and Zulu speakers recorded no English.
_ENG_LANGUAGES = {
    lang: ["eng-Latn"] for lang in _LANGUAGES if lang not in {"sot", "zul"}
}

_BIBTEX = r"""
@inproceedings{tonja_afri-mcqa_2026,
  address = {San Diego, California, United States},
  author = {Tonja, Atnafu Lambebo and Anand, Srija and Villa-Cueva, Emilio and Azime, Israel Abebe and Alabi, Jesujoba Oluwadara and Mohamed, Muhidin A. and Yadeta, Debela Desalegn and Abadi, Negasi Haile and Oppong, Abigail and Obiefuna, Nnaemeka Casmir and Abdulmumin, Idris and Etori, Naome A and Wairagala, Eric Peter and Tshinu, Kanda Patrick and Emmanuel, Imanigirimbabazi and Malema, Gabofetswe and Aji, Alham Fikri and Adelani, David Ifeoluwa and Solorio, Thamar},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2026.acl-long.1869},
  editor = {Liakata, Maria and Moreira, Viviane P. and Zhang, Jiajun and Jurgens, David},
  isbn = {979-8-89176-390-6},
  month = jul,
  pages = {40249--40282},
  publisher = {Association for Computational Linguistics},
  title = {Afri-{MCQA}: Multimodal Cultural Question Answering for {A}frican Languages},
  url = {https://aclanthology.org/2026.acl-long.1869/},
  year = {2026},
}
"""

_SOURCE = (
    "Culturally grounded multiple choice questions about photographs, written and "
    "recorded aloud by native speakers of 16 African languages."
)

_CONSTRUCTION = (
    "Built from the official dev split, the only one with an answer key. Each question "
    "is ranked against its own four options. Options are shuffled by a hash of the "
    "question, because the source lists the correct answer first. Rows missing what the "
    "task needs or listing their answer among their own distractors are dropped, and "
    "the same question about the same photograph is kept once. Construction script: "
    "scripts/data/afri_mcqa_multiple_choice/create_data.py."
)

_COMMON: dict[str, Any] = {
    "reference": "https://aclanthology.org/2026.acl-long.1869/",
    "type": "VisionCentricQA",
    "eval_splits": ["dev"],
    "main_score": "accuracy",
    "date": ("2025-01-01", "2026-01-15"),
    "task_subtypes": ["Question answering"],
    "license": "cc-by-nc-4.0",
    "annotations_creators": "human-annotated",
    "dialect": [],
    "sample_creation": "created",
    "bibtex_citation": _BIBTEX,
    "is_beta": True,
}


class AfriMCQAVisionCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQAVisionCentricQA",
        description=(
            f"{_SOURCE} Given a photograph and a written question about it in the native "
            "language, pick the correct answer from that question's own options. "
            f"{_CONSTRUCTION}"
        ),
        dataset={
            "path": "vnahata/AfriMCQA-multiple-choice",
            "revision": "dbbf7df4ca4ca0b319d94625dfe1b8e36391e204",
        },
        category="it2t",
        modalities=["image", "text"],
        eval_langs=_LANGUAGES,
        domains=["Scene"],
        prompt={"query": "Answer this question about the image."},
        **_COMMON,
    )


class AfriMCQASpokenVisionCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQASpokenVisionCentricQA",
        description=(
            f"{_SOURCE} Given a photograph and a native speaker's recording of a question "
            "about it in their own language, pick the correct answer from that question's "
            "own options, written in the same language. The written question is not part "
            f"of the query, so the model has to understand the speech. {_CONSTRUCTION}"
        ),
        dataset={
            "path": "vnahata/AfriMCQA-spoken-multiple-choice",
            "revision": "138aff7b0d6fa91ddec755d79b986af8e3b46ff2",
        },
        category="ia2t",
        modalities=["image", "audio", "text"],
        eval_langs=_LANGUAGES,
        domains=["Scene", "Spoken"],
        prompt={"query": "Answer the spoken question about the image."},
        **_COMMON,
    )


class AfriMCQASpokenEngVisionCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="AfriMCQASpokenEngVisionCentricQA",
        description=(
            f"{_SOURCE} Given a photograph and the same speakers' English recording of a "
            "question about it, pick the correct English answer from that question's own "
            "options. Subsets are named for the speakers' language; Sesotho and Zulu "
            f"recorded no English. {_CONSTRUCTION}"
        ),
        dataset={
            "path": "vnahata/AfriMCQA-spoken-eng-multiple-choice",
            "revision": "68ea3e81d55c2297af044ea599e654ac1d33d087",
        },
        category="ia2t",
        modalities=["image", "audio", "text"],
        eval_langs=_ENG_LANGUAGES,
        domains=["Scene", "Spoken"],
        prompt={"query": "Answer the spoken question about the image."},
        **_COMMON,
    )
