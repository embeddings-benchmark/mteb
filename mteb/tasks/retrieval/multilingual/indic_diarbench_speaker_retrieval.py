from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_DATASET_PATH = "vnahata/IndicDiarBench-speaker-retrieval"
_DATASET_REVISION = "e484d66d7f797af19fc465bfabad2ef776cbe457"

_LANGUAGES = {
    "ben": ["ben-Beng"],
    "guj": ["guj-Gujr"],
    "hin": ["hin-Deva"],
    "kan": ["kan-Knda"],
    "mal": ["mal-Mlym"],
    "mar": ["mar-Deva"],
    "ory": ["ory-Orya"],
    "pan": ["pan-Guru"],
    "tam": ["tam-Taml"],
    "tel": ["tel-Telu"],
}

_BIBTEX = r"""
@inproceedings{mehendale_indicdiarbench_2026,
  author = {Deovrat Mehendale and Aditya Mehndiratta and Dhruv Subhash Rathi and Kaushal Bhogale and Mitesh M Khapra},
  booktitle = {{Interspeech 2026}},
  doi = {10.21437/Interspeech.2026-2484},
  issn = {2958-1796},
  pages = {4212--4216},
  title = {{Indic DiarBench: A Multilingual Joint Diarization and ASR Benchmark for Indian Languages}},
  year = {2026},
}
"""


class IndicDiarBenchSpeakerA2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="IndicDiarBenchSpeakerA2ARetrieval",
        description=(
            "Speaker retrieval over conversational speech in 10 languages of India: "
            "given a clip of one speaker, find other clips of that same speaker. Identity "
            "pairs the recording session with the speaker, and the corpus holds the other "
            "speakers of the same session as the hardest distractors. Only far-field and "
            "in-the-wild recordings are used, where all speakers share one acoustic "
            "space; near-field recordings, where each remote participant had their own "
            "microphone, are left out because the channel alone would identify the "
            "speaker. Queries are a speaker's earliest turns and positives start at least "
            "20 s after them, every speaker has another voice from the same session in "
            "the corpus, and clips are 2 to 15 s with at most 0.25 s of other speakers' "
            "speech. Languages with fewer than 10 speakers after this are left out. "
            "Construction script: scripts/data/indic_diarbench_speaker/create_data.py."
        ),
        reference="https://arxiv.org/abs/2607.23808",
        dataset={"path": _DATASET_PATH, "revision": _DATASET_REVISION},
        type="Any2AnyMultilingualRetrieval",
        category="a2a",
        modalities=["audio"],
        eval_splits=["test"],
        eval_langs=_LANGUAGES,
        main_score="ndcg_at_10",
        date=("2025-01-01", "2026-07-26"),
        domains=["Spoken"],
        task_subtypes=["Speech Retrieval"],
        license="cc-by-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        prompt={"query": "Find other recordings of this speaker."},
        bibtex_citation=_BIBTEX,
        is_beta=True,
    )
