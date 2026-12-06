from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

from datasets import Dataset, Video
from huggingface_hub import hf_hub_download

from mteb._hf_archives import extract_zip_members, list_zip_members
from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_REPO = "Mutonix/Vript"
_REVISION = "acc278efb0ee249d646eef8a6b023595ca7efb93"
_SHARDS = [f"vript_short_videos_clips/shorts_clips_{k}_of_42.zip" for k in range(1, 43)]
_CAPTIONS = "vript_captions/vript_short_videos_captions.jsonl"
_N_CLIPS = 1000
_STATIC = ("static", "no movement", "no camera movement", "stationary", "fixed")


class VriptCameraRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="VriptCameraRetrieval",
        description=(
            "Retrieve a short-video clip from a description of its shot type and camera movement. "
            "Vript pairs about 420K clips with captions that a multimodal model wrote with the "
            "frames and the script in view, so the labels are model-written, not human gold. Here "
            "the query is the 'shot_type' and 'camera_movement' fields of one clip (for example "
            "'Medium close-up to long shot transition. Static camera with a quick zoom out.'), and "
            "a fixed sample of 1,000 clips from the 42 short-video clip archives is the corpus. Only "
            "the 1,656 annotated clips whose camera movement is not described as static can be "
            "sampled."
        ),
        reference="https://arxiv.org/abs/2406.06040",
        dataset={"path": _REPO, "revision": _REVISION},
        type="Any2AnyRetrieval",
        category="t2v",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["text", "video"],
        date=("2024-06-10", "2024-06-10"),
        domains=["Web", "Entertainment"],
        task_subtypes=["Caption Pairing"],
        license="not specified",  # the upstream repo states no licence on its card
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="LM-generated and verified",
        bibtex_citation=r"""
@misc{yang_vript_2024,
  archiveprefix = {arXiv},
  author = {Yang, Dongjie and Huang, Suyuan and Lu, Chengqiang and Han, Xiaodong and Zhang, Haoxin and Gao, Yan and Hu, Yao and Zhao, Hai},
  eprint = {2406.06040},
  primaryclass = {cs.CV},
  title = {Vript: A Video Is Worth Thousands of Words},
  url = {https://arxiv.org/abs/2406.06040},
  year = {2024},
}
""",
        prompt={
            "query": "Find the video clip whose shot type and camera movement match the given description."
        },
        is_beta=True,
    )

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = {"default": {}}
        captions_file = hf_hub_download(
            _REPO, _CAPTIONS, repo_type="dataset", revision=_REVISION
        )
        captions: dict[str, str] = {}
        with pathlib.Path(captions_file).open(encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                caption = record["caption"]
                movement = (caption.get("camera_movement") or "").strip()
                shot = (caption.get("shot_type") or "").strip()
                if (
                    movement
                    and shot
                    and not any(s in movement.lower() for s in _STATIC)
                ):
                    captions[record["clip_id"]] = f"{shot} {movement}"

        clips: dict[str, tuple[str, str]] = {}  # clip id -> (archive, member)
        for archive in _SHARDS:
            for member in list_zip_members(_REPO, _REVISION, archive):
                clip_id = member.rsplit("/", 1)[-1].removesuffix(".mp4")
                if member.endswith(".mp4") and clip_id in captions:
                    clips[clip_id] = (archive, member)
        chosen = sorted(clips, key=lambda c: hashlib.sha256(c.encode()).hexdigest())[
            :_N_CLIPS
        ]

        paths: dict[str, str] = {}
        for archive in _SHARDS:
            wanted = [clips[c][1] for c in chosen if clips[c][0] == archive]
            if wanted:
                # the archives are far larger than the sampled clips: read just those members
                paths |= extract_zip_members(
                    _REPO, _REVISION, archive, wanted, remote=True
                )

        ids = sorted(chosen)
        queries = Dataset.from_dict({"id": ids, "text": [captions[c] for c in ids]})
        corpus = Dataset.from_dict(
            {"id": ids, "video": [paths[clips[c][1]] for c in ids]}
        ).cast_column("video", Video())
        for split in self.metadata.eval_splits:
            self.dataset["default"][split] = RetrievalSplitData(
                queries=queries,
                corpus=corpus,
                relevant_docs={c: {c: 1} for c in ids},
                top_ranked=None,
            )
        self.data_loaded = True
