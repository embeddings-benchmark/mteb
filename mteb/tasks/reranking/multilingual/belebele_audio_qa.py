from __future__ import annotations

from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata
from mteb.timing import TimingStack

from ._belebele_audio_data import SOURCE_REPO, SOURCE_REVISION


class BelebeleAT2TReranking(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="BelebeleAT2TReranking",
        dataset={"path": SOURCE_REPO, "revision": SOURCE_REVISION},
        description=(
            "Given a human-read 2M-Belebele passage and its written question in "
            "the same language, rank the four original written answers. The "
            "recording uses one take per sentence in source order and can "
            "include multiple speakers."
        ),
        reference="https://aclanthology.org/2025.findings-acl.569/",
        type="Any2AnyReranking",
        category="at2t",
        modalities=["audio", "text"],
        eval_splits=["test"],
        eval_langs={"eng_Latn": ["eng-Latn"], "swh_Latn": ["swh-Latn"]},
        main_score="accuracy",
        # Use the first paper date because recording dates are unspecified.
        date=("2024-12-11", "2024-12-11"),
        domains=["Spoken", "Written"],
        task_subtypes=["Question answering"],
        license="cc-by-sa-4.0",
        annotations_creators="expert-annotated",
        dialect=[],
        sample_creation="multiple",
        is_public=True,
        bibtex_citation=r"""
@inproceedings{costa-jussa-etal-2025-2m,
  title = {2{M}-{BELEBELE}: Highly Multilingual Speech and {A}merican {S}ign {L}anguage Comprehension Dataset},
  author = {Costa-jussà, Marta R. and Yu, Bokai and Andrews, Pierre and Alastruey, Belen and Camgoz, Necati Cihan and Chuang, Joe and Maillard, Jean and Ropers, Christophe and Turkatenko, Arina and Wood, Carleigh},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2025},
  year = {2025},
  pages = {10893--10904},
  doi = {10.18653/v1/2025.findings-acl.569},
  url = {https://aclanthology.org/2025.findings-acl.569/},
}
""",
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

        from ._belebele_audio_data import cache_root, load_subset, prepare_subset

        root = cache_root()
        timer = timer or TimingStack()
        with timer("Data loading", log_message=f"Loading {self.metadata.name}..."):
            self.dataset = {
                subset: {"test": load_subset(prepare_subset(root, subset))}
                for subset in self.hf_subsets
            }
        self.data_loaded = True
