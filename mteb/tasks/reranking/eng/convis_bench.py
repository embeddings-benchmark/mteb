from __future__ import annotations

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata


class ConViSBenchVT2VReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="ConViSBenchVT2VReranking",
        description=(
            "Concept conditioned video to video reranking on ConViS-Bench. A "
            "query is an anchor clip plus the name of a concept (main action, "
            "main subjects, main objects or location). The candidates are the "
            "four clips of the paper's candidate set for that anchor, for the "
            "54 sets where all four have released human ratings. The relevant "
            "candidate is the one with the highest mean rating for that concept "
            "(about six ratings on a 1 to 5 scale, exact ties all relevant). "
            "The paper's rankings are not released, so relevance is derived from "
            "the pair ratings and scores are not comparable with the paper. 216 "
            "queries over 54 anchors. The clips come from FineVideo."
        ),
        reference="https://arxiv.org/abs/2509.19245",
        dataset={
            "path": "omkar334/ConViS-Bench-MTEB",
            # TODO: replace with the commit hash of the upload of the paper sets.
            "revision": "TODO",
        },
        type="Any2AnyReranking",
        category="vt2v",
        modalities=["video", "text"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="hit_rate_at_1",
        date=("2025-04-01", "2025-09-23"),
        domains=["Activity", "Web"],
        task_subtypes=[],
        license="cc-by-nc-4.0",
        annotations_creators="human-annotated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{liberatori_convis-bench_2025,
  archiveprefix = {arXiv},
  author = {Liberatori, Benedetta and Conti, Alessandro and Vaquero, Lorenzo and Wang, Yiming and Ricci, Elisa and Rota, Paolo},
  booktitle = {Advances in Neural Information Processing Systems},
  eprint = {2509.19245},
  title = {ConViS-Bench: Estimating Video Similarity Through Semantic Concepts},
  year = {2025},
}
""",
        prompt={
            "query": (
                "Given a video and a concept, retrieve the video that is most "
                "similar to it with respect to that concept."
            )
        },
        is_public=True,
    )
