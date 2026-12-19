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


def _load_wit_i2t_data(
    path: str, langs: list[str], splits: list[str], revision: str | None = None
) -> dict[str, dict[str, RetrievalSplitData]]:
    split = splits[0]
    dataset: dict[str, dict[str, RetrievalSplitData]] = {}

    for lang in langs:
        lang_data = load_dataset(path, split=lang, revision=revision)
        source_ids = list(lang_data["image_id"])
        valid_indices = []
        query_ids = []
        corpus_ids = []
        corpus_texts = []
        relevant_docs = {}

        for index, (source_id, raw_captions) in enumerate(
            zip(source_ids, lang_data["captions"], strict=True)
        ):
            captions = [caption for caption in raw_captions if caption.strip()]
            if not captions:
                continue

            valid_indices.append(index)
            query_id = f"query-{source_id}"
            query_ids.append(query_id)
            relevant_docs[query_id] = {}
            for caption_index, caption in enumerate(captions):
                corpus_id = f"corpus-{source_id}-{caption_index}"
                corpus_ids.append(corpus_id)
                corpus_texts.append(caption)
                relevant_docs[query_id][corpus_id] = 1

        queries = (
            lang_data.select(valid_indices)
            .select_columns(["image"])
            .add_column("id", query_ids)
        )
        corpus = Dataset.from_dict({"id": corpus_ids, "text": corpus_texts})
        dataset[lang] = {
            split: RetrievalSplitData(
                queries=queries,
                corpus=corpus,
                relevant_docs=relevant_docs,
                top_ranked=None,
            )
        }

    return dataset


class WITT2IRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WITT2IRetrieval",
        superseded_by="WITT2IRetrieval.v2",
        description="Retrieve images based on multilingual descriptions.",
        reference="https://proceedings.mlr.press/v162/bugliarello22a/bugliarello22a.pdf",
        dataset={
            "path": "mteb/WITT2IRetrieval",
            "revision": "2efdca4d8cbe9c815102f0f06eae6e7ed799c011",
        },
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


class WITI2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="WITI2TRetrieval",
        superseded_by="WITI2TRetrieval.v2",
        description="Retrieve multilingual captions based on images.",
        reference="https://proceedings.mlr.press/v162/bugliarello22a/bugliarello22a.pdf",
        dataset={
            "path": "mteb/wit",
            "revision": "91ac153f1371a98b209ed763205e25e115ecd06e",
        },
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

    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return

        self.dataset = _load_wit_i2t_data(
            path=self.metadata.dataset["path"],
            langs=self.hf_subsets,
            splits=self.metadata.eval_splits,
            revision=self.metadata.dataset["revision"],
        )
        self.data_loaded = True


def _select_wit_images(
    sources: dict[str, Dataset],
) -> dict[str, dict[str, tuple[int, list[str]]]]:
    owners: dict[tuple[str, str], set[str]] = defaultdict(set)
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
                owners[lang, text].add(image_id)
            candidates[image_id][lang] = index, texts

    # Retrieval is evaluated within each language. Remove ambiguous captions
    # before deciding which language keeps a shared image.
    eligible = {}
    for image_id, options in candidates.items():
        choices = {}
        for lang, (index, texts) in options.items():
            unique = [text for text in texts if len(owners[lang, text]) == 1]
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


def _load_wit_v2(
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


_V2_CHANGE = (
    " Version 2 uses image-disjoint language subsets. It drops blank and duplicate "
    "images, captions shorter than four characters and captions shared by distinct "
    "image IDs within a language. "
    "A shared image goes to the language with the most distinct remaining captions, "
    "preferring smaller subsets in ties."
)


class _WITRetrievalV2(AbsTaskRetrieval):
    def load_data(self, num_proc: int | None = None, **kwargs: Any) -> None:
        if self.data_loaded:
            return
        self.dataset = _load_wit_v2(
            self.metadata.dataset["path"],
            self.metadata.dataset["revision"],
            self.hf_subsets,
            image_queries=self.metadata.category == "i2t",
        )
        self.data_loaded = True


class WITT2IRetrievalV2(_WITRetrievalV2):
    metadata = WITT2IRetrieval.metadata.model_copy(
        update={
            "name": "WITT2IRetrieval.v2",
            "description": WITT2IRetrieval.metadata.description + _V2_CHANGE,
            "dataset": WITI2TRetrieval.metadata.dataset.copy(),
            "adapted_from": ["WITT2IRetrieval", "WITI2TRetrieval"],
            "superseded_by": None,
        }
    )


class WITI2TRetrievalV2(_WITRetrievalV2):
    metadata = WITI2TRetrieval.metadata.model_copy(
        update={
            "name": "WITI2TRetrieval.v2",
            "description": WITI2TRetrieval.metadata.description + _V2_CHANGE,
            "adapted_from": ["WITI2TRetrieval"],
            "superseded_by": None,
        }
    )
