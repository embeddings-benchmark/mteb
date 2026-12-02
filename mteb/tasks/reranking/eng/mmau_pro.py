from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class MMAUProAT2TReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="MMAUProAT2TReranking",
        description=(
            "Audio+text-to-text multiple-choice question answering on MMAU-Pro. "
            "Given one real-world audio clip (speech, sound, music or a mix) and "
            "a written question, rank the four source answer options. Uses the "
            "1,488 single-audio, closed-ended items with exactly four options and "
            "a clip of at most 60 seconds. Open-ended, instruction-following, "
            "multi-audio, voice-chat and spatial items are excluded, as are 180 "
            "templated trend items whose answer follows from the question wording."
        ),
        reference="https://arxiv.org/abs/2508.13992",
        dataset={
            "path": "omkar334/MMAU-Pro-AT2T-Reranking",
            "revision": "5bda2426ea3a573c643248f442f293d520d97999",
        },
        type="Any2AnyReranking",
        category="at2t",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2025-08-19", "2025-08-19"),
        domains=["AudioScene", "Spoken", "Music"],
        task_subtypes=["Question answering"],
        license="cc-by-nc-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="created",
        bibtex_citation=r"""
@article{kumar2025mmau,
  archiveprefix = {arXiv},
  author = {Kumar, Sonal and Sedl{\'a}{\v{c}}ek, {\v{S}}imon and Lokegaonkar, Vaibhavi and L{\'o}pez, Fernando and Yu, Wenyi and Anand, Nishit and Ryu, Hyeonggon and Chen, Lichang and Pli{\v{c}}ka, Maxim and Hlav{\'a}{\v{c}}ek, Miroslav and others},
  eprint = {2508.13992},
  journal = {arXiv preprint arXiv:2508.13992},
  title = {MMAU-Pro: A Challenging and Comprehensive Benchmark for Holistic Evaluation of Audio General Intelligence},
  year = {2025},
}
""",
        is_public=True,
    )
