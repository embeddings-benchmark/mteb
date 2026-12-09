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
            "Retrieve the English Wikipedia page screenshot that answers an encyclopedic question "
            "about an entity depicted in a Wikimedia Commons video. Queries combine a .webm video "
            "and a knowledge-seeking question from WikiVideoQA (arXiv:2612.04507), while the "
            "corpus consists of Wikipedia page screenshots from Tevatron/wiki-ss-corpus (DSE, "
            "EMNLP 2024). To prevent frame-overlap leakage and ensure visual-document groundability, "
            "only videos that are 10-180s, <=100 MiB, decodable by torchcodec, and NOT embedded on "
            "the target Wikipedia page are retained, alongside one representative non-visual-only "
            "question per (video, entity) pair whose supporting evidence appears within the "
            "top-500-word screenshot area (including multi-entity videos where the question "
            "disambiguates which depicted entity's page to retrieve). The ~50.8k-page corpus is "
            "the entity-level intersection of WikiVideoQA's official 200k KB (InfoSeek plus CLIP "
            "visual-neighbor distractors) and Tevatron/wiki-ss-corpus, unioned with all gold pages."
        ),
        reference="https://arxiv.org/abs/2612.04507",
        dataset={
            "path": "whybe-choi/OmniWikiVT2IRetrieval",
            "revision": "cea3ca0ab736402f333e78e0f2d30c9d38de2332",
        },
        type="Any2AnyRetrieval",
        category="vt2i",
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        modalities=["video", "text", "image"],
        date=("2026-12-01", "2026-12-09"),
        domains=["Encyclopaedic", "Web"],
        task_subtypes=["Cross-Modal Retrieval"],
        license="not specified",
        annotations_creators="LM-generated and reviewed",
        dialect=[],
        sample_creation="found",
        bibtex_citation=_BIBTEX_VT2I,
        prompt={
            "query": "Find the Wikipedia page screenshot that answers the question about the entity shown in this video."
        },
    )
