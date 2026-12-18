from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from typing import Any

from datasets import Dataset, load_dataset

from mteb._content_hashes import hash_image
from mteb.abstasks._statistics_calculation import is_black_or_white_image
from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_LANGUAGES = {
    "ar": ["ara-Arab"],
    "bg": ["bul-Cyrl"],
    "da": ["dan-Latn"],
    "el": ["ell-Grek"],
    "et": ["est-Latn"],
    "id": ["ind-Latn"],
    "ko": ["kor-Hang"],
    "ja": ["jpn-Jpan"],
    "tr": ["tur-Latn"],
    "vi": ["vie-Latn"],
    "en": ["eng-Latn"],
}

_WIT_DATASET = {
    "path": "mteb/wit",
    "revision": "91ac153f1371a98b209ed763205e25e115ecd06e",
}
_CLEANING = (
    " Language subsets have disjoint images. We exclude black or white images, "
    "captions shorter than four characters and captions shared by distinct image IDs. "
    "Shared images go to the language with the most distinct remaining captions, "
    "preferring smaller subsets in ties."
)


def _select_wit_images(
    sources: dict[str, Dataset],
) -> dict[str, dict[str, tuple[int, list[str]]]]:
    owners: dict[str, set[str]] = defaultdict(set)
    candidates: dict[str, dict[str, tuple[int, list[str]]]] = defaultdict(dict)
    for lang in _LANGUAGES:
        source = sources[lang]
        for index, (image_id, captions) in enumerate(
            zip(source["image_id"], source["captions"], strict=True)
        ):
            if lang in candidates[image_id]:
                raise ValueError(f"Repeated WIT image ID {image_id} in {lang}")
            texts = sorted({c.strip() for c in captions if len(c.strip()) >= 4})
            for text in texts:
                owners[text].add(image_id)
            candidates[image_id][lang] = index, texts

    # A generic caption associated with different images cannot distinguish
    # them. Remove it before deciding which language keeps a shared image.
    eligible = {}
    for image_id, options in candidates.items():
        choices = {}
        for lang, (index, texts) in options.items():
            unique = [text for text in texts if len(owners[text]) == 1]
            if unique:
                choices[lang] = (index, unique)
        if choices:
            eligible[image_id] = choices

    selected: dict[str, dict[str, tuple[int, list[str]]]] = {
        lang: {} for lang in _LANGUAGES
    }
    seen: set[str] = set()
    # Place the least flexible images first. Keep the most captions possible,
    # then favour the smaller pool. Resolve ties independently of source order.
    for image_id, choices in sorted(eligible.items(), key=lambda x: (len(x[1]), x[0])):
        lang = min(
            choices,
            key=lambda key: (
                -len(choices[key][1]),
                len(selected[key]),
                sha256(f"{image_id}:{key}".encode()).digest(),
            ),
        )
        index, texts = choices[lang]
        image = sources[lang][index]["image"]
        digest = hash_image(image)
        if digest in seen or is_black_or_white_image(image):
            continue
        seen.add(digest)
        selected[lang][image_id] = index, texts
    return selected


def _load_wit(
    path: str, revision: str, langs: list[str], *, image_queries: bool
) -> dict[str, dict[str, RetrievalSplitData]]:
    # Use the same source images and relevance edges in both directions. Compute
    # the assignment over all languages even when only one subset is requested.
    sources = load_dataset(path, revision=revision)
    selected = _select_wit_images(sources)
    dataset = {}
    for lang in langs:
        indices = []
        text_ids = []
        captions = []
        qrels: dict[str, dict[str, int]] = {}
        for image_id, (index, texts) in selected[lang].items():
            indices.append(index)
            for position, text in enumerate(texts):
                text_id = f"{image_id}-{position}"
                text_ids.append(text_id)
                captions.append(text)
                qid, did = (image_id, text_id) if image_queries else (text_id, image_id)
                qrels.setdefault(qid, {})[did] = 1
        images = (
            sources[lang]
            .select(indices)
            .select_columns(["image_id", "image"])
            .rename_column("image_id", "id")
        )
        descriptions = Dataset.from_dict({"id": text_ids, "text": captions})
        dataset[lang] = {
            "test": RetrievalSplitData(
                queries=images if image_queries else descriptions,
                corpus=descriptions if image_queries else images,
                relevant_docs=qrels,
                top_ranked=None,
            )
        }
    return dataset


class _WITRetrieval(AbsTaskRetrieval):
    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_wit(
            self.metadata.dataset["path"],
            self.metadata.dataset["revision"],
            self.hf_subsets,
            image_queries=self.metadata.category == "i2t",
        )
        self.data_loaded = True


class WITT2IRetrieval(_WITRetrieval):
    metadata = TaskMetadata(
        name="WITT2IRetrieval",
        description="Retrieve images based on multilingual descriptions." + _CLEANING,
        reference="https://proceedings.mlr.press/v162/bugliarello22a/bugliarello22a.pdf",
        dataset=_WIT_DATASET,
        type="Any2AnyMultilingualRetrieval",
        category="t2i",
        eval_splits=["test"],
        eval_langs=_LANGUAGES,
        main_score="ndcg_at_10",
        date=("2022-01-01", "2022-12-31"),
        domains=["Encyclopaedic", "Written"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["text", "image"],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{bugliarello_iglue_2022,
  title = {{IGLUE}: A Benchmark for Transfer Learning across Modalities, Tasks, and Languages},
  author = {Bugliarello, Emanuele and Liu, Fangyu and Pfeiffer, Jonas and Reddy, Siva and Elliott, Desmond and Ponti, Edoardo Maria and Vuli{\'c}, Ivan},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning},
  pages = {2370--2392},
  year = {2022},
  editor = {Chaudhuri, Kamalika and Jegelka, Stefanie and Song, Le and Szepesvari, Csaba and Niu, Gang and Sabato, Sivan},
  volume = {162},
  series = {Proceedings of Machine Learning Research},
  month = {17--23 Jul},
  publisher = {PMLR},
  pdf = {https://proceedings.mlr.press/v162/bugliarello22a/bugliarello22a.pdf},
  url = {https://proceedings.mlr.press/v162/bugliarello22a.html},
}
""",
    )


class WITI2TRetrieval(_WITRetrieval):
    metadata = TaskMetadata(
        name="WITI2TRetrieval",
        description="Retrieve multilingual captions based on images." + _CLEANING,
        reference="https://proceedings.mlr.press/v162/bugliarello22a/bugliarello22a.pdf",
        dataset=_WIT_DATASET,
        type="Any2AnyMultilingualRetrieval",
        category="i2t",
        eval_splits=["test"],
        eval_langs=_LANGUAGES,
        main_score="ndcg_at_10",
        date=("2022-01-01", "2022-12-31"),
        domains=["Encyclopaedic", "Written"],
        task_subtypes=["Image Text Retrieval"],
        license="cc-by-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        modalities=["image", "text"],
        sample_creation="found",
        adapted_from=["WITT2IRetrieval"],
        bibtex_citation=r"""
@inproceedings{bugliarello_iglue_2022,
  title = {{IGLUE}: A Benchmark for Transfer Learning across Modalities, Tasks, and Languages},
  author = {Bugliarello, Emanuele and Liu, Fangyu and Pfeiffer, Jonas and Reddy, Siva and Elliott, Desmond and Ponti, Edoardo Maria and Vuli{\'c}, Ivan},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning},
  pages = {2370--2392},
  year = {2022},
  editor = {Chaudhuri, Kamalika and Jegelka, Stefanie and Song, Le and Szepesvari, Csaba and Niu, Gang and Sabato, Sivan},
  volume = {162},
  series = {Proceedings of Machine Learning Research},
  month = {17--23 Jul},
  publisher = {PMLR},
  pdf = {https://proceedings.mlr.press/v162/bugliarello22a/bugliarello22a.pdf},
  url = {https://proceedings.mlr.press/v162/bugliarello22a.html},
}
""",
        prompt={"query": "Find a caption describing the following image."},
    )
