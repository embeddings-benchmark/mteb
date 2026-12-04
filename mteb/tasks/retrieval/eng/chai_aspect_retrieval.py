from __future__ import annotations

from typing import Any

from datasets import Dataset, Video, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_REVISION = "1af78af222f663736ac40205f796a00bbfa2196c"


class CHAIAspectRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="CHAIAspectRetrieval",
        description=(
            "Retrieve a video from one aspect-specific caption. The CHAI test set describes each of "
            "1,000 clips (about 6 s) in five aspects: subjects, scene, motion, spatial layout and "
            "camera dynamics. The five human-revised captions of a clip are separate queries "
            "(5,000 in all) against a corpus of the 1,000 clips, so a camera or spatial caption "
            "has to be matched to the clip without the subject or scene words that name it."
        ),
        reference="https://arxiv.org/abs/2604.21718",
        dataset={
            "path": "chancharikm/CHAI_testset",
            "revision": _REVISION,
        },
        type="Any2AnyRetrieval",
        category="t2v",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["text", "video"],
        date=("2026-04-22", "2026-04-22"),
        domains=["Web", "Entertainment"],
        task_subtypes=["Caption Pairing"],
        license="not specified",  # upstream repo states no licence ("TODO" in the README)
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{lin_building_2026,
  author = {Lin, Zhiqiu and Mitra, Chancharik and Cen, Siyuan and Li, Isaac and Huang, Yuhan and Ling, Yu Tong Tiffany and Wang, Hewei and Pi, Irene and Zhu, Shihang and Rao, Ryan and Liu, George and Li, Jiaxi and Li, Ruojin and Han, Yili and Du, Yilun and Ramanan, Deva},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  title = {Building a Precise Video Language with Human--AI Oversight},
  year = {2026},
}
""",
        prompt={
            "query": "Find the video clip that matches the given description of one aspect of it."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        for split in self.metadata.eval_splits:
            # The repo also holds three differently-shaped JSON files for other tasks.
            ds = load_dataset(
                self.metadata.dataset["path"],
                revision=self.metadata.dataset["revision"],
                data_files="test_split.json",
                split="train",
            ).select_columns(["video_id", "video_url", "caption_type", "final_caption"])

            # One record per (video, aspect): the captions are the queries, the unique videos the corpus.
            query_rows: list[dict] = []
            corpus_rows: dict[str, str] = {}
            relevant_docs: dict[str, dict[str, int]] = {}
            for row in ds:
                video_id = row["video_id"].removesuffix(".mp4")
                qid = f"{video_id}__{row['caption_type']}"
                query_rows.append({"id": qid, "text": row["final_caption"].strip()})
                corpus_rows[video_id] = row["video_url"].replace(
                    "/resolve/main/", f"/resolve/{_REVISION}/"
                )
                relevant_docs[qid] = {video_id: 1}
            corpus = Dataset.from_dict(
                {"id": list(corpus_rows), "video": list(corpus_rows.values())}
            ).cast_column("video", Video())
            self.dataset["default"][split] = RetrievalSplitData(
                queries=Dataset.from_list(query_rows),
                corpus=corpus,
                relevant_docs=relevant_docs,
                top_ranked=None,
            )
        self.data_loaded = True
