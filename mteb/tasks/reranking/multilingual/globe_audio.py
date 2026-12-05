from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_LANGUAGES = {
    "en": ["eng-Latn"],
    "zh": ["zho-Hans"],
    "sg": ["eng-Latn"],
    "ru": ["rus-Cyrl"],
    "th": ["tha-Thai"],
    "bn": ["ben-Beng"],
}


class GlobeAudioAT2TReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="GlobeAudioAT2TReranking",
        description=(
            "GlobeAudio audio+text-to-text multiple-choice question answering. "
            "Given a 20 to 40 second clip of natural speech from online video "
            "and a question written by a native speaker in the language of the "
            "clip, rank the four original answer options. Covers English, "
            "Chinese, Singlish (subset sg), Russian, Thai, and Bengali with 333 "
            "sampled items per language."
        ),
        reference="https://arxiv.org/abs/2606.08194",
        dataset={
            "path": "omkar334/GlobeAudio-MTEB",
            "revision": "c6531f0439db50b216263b270c3847984d0f5b35",
        },
        type="Any2AnyReranking",
        category="at2t",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs=_LANGUAGES,
        main_score="accuracy",
        date=("2026-02-05", "2026-06-06"),
        domains=["Spoken", "Speech", "Web"],
        task_subtypes=["Question answering"],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=["Singlish"],
        sample_creation="created",
        bibtex_citation=r"""
@article{tan_globeaudio_2026,
  author = {Tan, Ryner and Zhang, Wenxuan},
  journal = {arXiv preprint arXiv:2606.08194},
  title = {GlobeAudio: A Multilingual Multicultural Benchmark for Naturalistic Evaluation of Large Audio-Language Models},
  year = {2026},
}
""",
        is_public=True,
    )
