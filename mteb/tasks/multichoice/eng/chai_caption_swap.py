from __future__ import annotations

import random
from typing import Any

from datasets import Dataset, Video, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_REVISION = "1af78af222f663736ac40205f796a00bbfa2196c"
_ERROR_FIELDS = [
    "replacement_error_revised_caption",
    "deletion_error_revised_caption",
    "insertion_error_revised_caption",
]
_ASPECT_NAMES = {
    "subject": "subjects",
    "scene": "scene",
    "motion": "motion",
    "spatial": "spatial layout",
    "camera": "camera",
}


class CHAICaptionSwapVideoCentricQA(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CHAICaptionSwap",
        description=(
            "Pick the caption that is correct for one aspect of a video. The query is a CHAI test clip "
            "and a question naming the aspect (subjects, scene, motion, spatial layout or camera). The "
            "candidates are the human-revised caption and three corrupted copies of it written by a "
            "language model: one with a changed fact (for example a reversed direction), one with a "
            "detail left out and one with an invented detail. Only records that carry all three "
            "corruptions are used."
        ),
        reference="https://arxiv.org/abs/2604.21718",
        dataset={"path": "chancharikm/CHAI_testset", "revision": _REVISION},
        type="VideoCentricQA",
        category="vt2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="accuracy",
        date=("2026-04-22", "2026-04-22"),
        domains=["Web", "Entertainment"],
        task_subtypes=["Question answering"],
        license="not specified",  # upstream repo states no licence ("TODO" in the README)
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        modalities=["video", "text"],
        sample_creation="LM-generated and verified",
        bibtex_citation=r"""
@inproceedings{lin_building_2026,
  author = {Lin, Zhiqiu and Mitra, Chancharik and Cen, Siyuan and Li, Isaac and Huang, Yuhan and Ling, Yu Tong Tiffany and Wang, Hewei and Pi, Irene and Zhu, Shihang and Rao, Ryan and Liu, George and Li, Jiaxi and Li, Ruojin and Han, Yili and Du, Yilun and Ramanan, Deva},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  title = {Building a Precise Video Language with Human--AI Oversight},
  year = {2026},
}
""",
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        for split in self.metadata.eval_splits:
            ds = load_dataset(
                self.metadata.dataset["path"],
                revision=self.metadata.dataset["revision"],
                data_files="test_split.json",
                split="train",
            ).select_columns(
                [
                    "video_id",
                    "video_url",
                    "caption_type",
                    "final_caption",
                    *_ERROR_FIELDS,
                ]
            )
            query_rows: list[dict] = []
            corpus_rows: list[dict] = []
            relevant_docs: dict[str, dict[str, int]] = {}
            top_ranked: dict[str, list[str]] = {}
            for row in ds:
                gold = (row["final_caption"] or "").strip()
                wrong = [(row[f] or "").strip() for f in _ERROR_FIELDS]
                if not gold or not all(wrong) or gold in wrong or len(set(wrong)) < 3:
                    continue
                qid = f"q{len(query_rows)}"
                rng = random.Random(f"{row['video_id']}-{row['caption_type']}")
                candidates = [gold, *wrong]
                rng.shuffle(candidates)
                aspect = _ASPECT_NAMES[row["caption_type"]]
                query_rows.append(
                    {
                        "id": qid,
                        "text": f"Which caption correctly describes the {aspect} of this video?",
                        # pin the clip to the dataset revision instead of the moving `main`
                        "video": row["video_url"].replace(
                            "/resolve/main/", f"/resolve/{_REVISION}/"
                        ),
                    }
                )
                top_ranked[qid] = []
                for j, candidate in enumerate(candidates):
                    doc_id = f"{qid}_c{j}"
                    corpus_rows.append({"id": doc_id, "text": candidate})
                    top_ranked[qid].append(doc_id)
                    if candidate == gold:
                        relevant_docs[qid] = {doc_id: 1}
            self.dataset["default"][split] = RetrievalSplitData(
                queries=Dataset.from_list(query_rows).cast_column("video", Video()),
                corpus=Dataset.from_list(corpus_rows),
                relevant_docs=relevant_docs,
                top_ranked=top_ranked,
            )
        self.data_loaded = True
