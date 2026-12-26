from typing import Any

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.task_metadata import TaskMetadata

_BIBTEX = r"""
@inproceedings{ma_unifying_2024,
  address = {Miami, Florida, USA},
  author = {Ma, Xueguang and Lin, Sheng-Chieh and Li, Minghan and Chen, Wenhu and Lin, Jimmy},
  booktitle = {Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing},
  doi = {10.18653/v1/2024.emnlp-main.373},
  editor = {Al-Onaizan, Yaser and Bansal, Mohit and Chen, Yun-Nung},
  month = {nov},
  pages = {6492--6505},
  publisher = {Association for Computational Linguistics},
  title = {Unifying Multimodal Retrieval via Document Screenshot Embedding},
  url = {https://aclanthology.org/2024.emnlp-main.373/},
  year = {2024},
}
"""

_BIBTEX_VT2I = (
    r"""
@article{morini_wikivideoqa_2026,
  author = {Morini, Marco and Poppi, Tobia and Sarto, Sara and Schiffers, Florian and Cucchiara, Rita and Cornia, Marcella and Baraldi, Lorenzo},
  journal = {arXiv preprint arXiv:2612.04507},
  title = {WikiVideoQA: Linking Videos to Encyclopedic Knowledge},
  url = {https://arxiv.org/abs/2612.04507},
  year = {2026},
}
"""
    + _BIBTEX
)


class OmniWikiV2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OmniWikiV2IRetrieval",
        description=(
            "Retrieve the Wikipedia page screenshot on which a given video is embedded. Each query "
            "is a video embedded on an English Wikipedia page (drawn from Tevatron Wiki-SS-NQ train "
            "positives, kept only if 10-180s and decodable by torchcodec), and the gold documents "
            "are the page-screenshot images of every corpus page the video appears on. The corpus "
            "is those gold pages plus the BM25 hard negatives of the questions whose answer page "
            "carries a query video."
        ),
        reference="https://aclanthology.org/2024.emnlp-main.373/",
        dataset={
            "path": "whybe-choi/OmniWikiRetrieval",
            "revision": "10dc41f341a15352ae3639f4779afd420ed86c86",
        },
        type="Any2AnyRetrieval",
        category="v2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["video", "image"],
        date=("2001-01-15", "2026-09-08"),
        domains=["Encyclopaedic", "Web"],
        task_subtypes=[],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Find the Wikipedia page screenshot relevant to this video."},
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        # keep only the image corpus columns; the unused text is never loaded/decoded
        for subset in self.dataset.values():
            for split_data in subset.values():
                corpus = split_data["corpus"]
                keep = [c for c in ("id", "image") if c in corpus.column_names]
                split_data["corpus"] = corpus.select_columns(keep)


class OmniWikiV2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OmniWikiV2TRetrieval",
        description=(
            "Retrieve the text of the Wikipedia page on which a given video is embedded. Each query "
            "is a video embedded on an English Wikipedia page (drawn from Tevatron Wiki-SS-NQ train "
            "positives, kept only if 10-180s and decodable by torchcodec), and the gold documents "
            "are the page texts (title prepended) of every corpus page the video appears on. The "
            "corpus is those gold pages plus the BM25 hard negatives of the questions whose answer "
            "page carries a query video."
        ),
        reference="https://aclanthology.org/2024.emnlp-main.373/",
        dataset={
            "path": "whybe-choi/OmniWikiRetrieval",
            "revision": "10dc41f341a15352ae3639f4779afd420ed86c86",
        },
        type="Any2AnyRetrieval",
        category="v2t",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["video", "text"],
        date=("2001-01-15", "2026-09-08"),
        domains=["Encyclopaedic", "Web"],
        task_subtypes=[],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX,
        prompt={"query": "Find the Wikipedia page text relevant to this video."},
    )

    def dataset_transform(self, num_proc: int | None = None, **kwargs: Any) -> None:
        # keep only the text corpus columns; the unused image is never loaded/decoded
        for subset in self.dataset.values():
            for split_data in subset.values():
                corpus = split_data["corpus"]
                keep = [c for c in ("id", "text") if c in corpus.column_names]
                split_data["corpus"] = corpus.select_columns(keep)


class OmniWikiVT2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="OmniWikiVT2IRetrieval",
        description=(
            "Retrieve the English Wikipedia page screenshot answering an encyclopedic question "
            "about an entity in a Wikimedia Commons video. Queries pair a .webm video with a "
            "question from the validation and test splits of WikiVideoQA ([Morini et al., 2026]"
            "(https://arxiv.org/abs/2612.04507)), and the corpus consists of Wikipedia page "
            "screenshots from Wiki-SS ([Ma et al., 2024]"
            "(https://aclanthology.org/2024.emnlp-main.373/)). Upstream QA pairs were generated "
            "with Claude Sonnet 4.5, filtered with a multimodal LLM judge (calibrated on 1,000 "
            "human annotations) and LlavaGuard, and audited on 1,500 pairs by humans. We retain 10-180s, <=100 MiB videos not "
            "embedded on the target page (re-encoding AV1 to VP9), keeping one "
            "question per (video, entity) pair. Two independent passes of an LLM judge (Claude) compared "
            "video frames, screenshot and all upstream questions of each pair: a question is used only if "
            "both found that it needs the video, that the video identifies the entity and that the "
            "screenshot shows the answer. Pairs that another highly ranked page also answers are dropped. "
            "The corpus has 10,000 of the 50,820 Wiki-SS pages that overlap with WikiVideoQA's 200k KB: all "
            "gold pages, the top 10 pages of eight embedding models for each query, and random pages. Upstream QA annotations are "
            "[CC BY 4.0](https://huggingface.co/datasets/aimagelab/WikiVideoQA#license-and-attribution), "
            "Wikipedia screenshots CC BY-SA 4.0, and videos retain their Wikimedia Commons licenses."
        ),
        reference="https://arxiv.org/abs/2612.04507",
        dataset={
            "path": "mteb/OmniWikiVT2IRetrieval",
            "revision": "f24f4532469f3b6e15b321024a306a7728dd08e0",
        },
        type="Any2AnyRetrieval",
        category="vt2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["video", "text", "image"],
        date=("2001-01-15", "2026-12-09"),
        domains=["Encyclopaedic", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX_VT2I,
        prompt={
            "query": "Find the Wikipedia page screenshot that answers the question about the relevant entity shown in this video."
        },
    )
