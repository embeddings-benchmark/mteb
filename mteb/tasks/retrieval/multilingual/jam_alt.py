from __future__ import annotations

from typing import Any

from datasets import Audio, load_dataset

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata

_EVAL_LANGS = {
    "en": ["eng-Latn"],
    "fr": ["fra-Latn"],
    "de": ["deu-Latn"],
    "es": ["spa-Latn"],
}


def _load_jam_alt_data(
    splits: list[str],
    langs: list[str],
    dataset_args: dict[str, Any],
    query_column: str,
    corpus_column: str,
    qrels_column: str,
    **kwargs: Any,
) -> dict[str, dict[str, RetrievalSplitData]]:
    corpus = {lang: dict.fromkeys(splits) for lang in langs}
    queries = {lang: dict.fromkeys(splits) for lang in langs}
    relevant_docs = {lang: dict.fromkeys(splits) for lang in langs}

    split = "test"
    ds = load_dataset(**dataset_args, split=split)

    # Cast audio column once if needed
    if "audio" in ds.column_names:
        ds = ds.cast_column("audio", Audio(decode=True))

    # Group indices by language
    lang_indices = {lang: [] for lang in langs}
    for idx, row in enumerate(ds):
        lang = row["song_language"]
        if lang in lang_indices:
            lang_indices[lang].append(idx)

    for lang, indices in lang_indices.items():
        if not indices:
            continue

        # Use select to avoid copying data
        lang_ds = ds.select(indices)

        # Generate IDs using map (avoids creating new dataset)
        def add_corpus_id(example: dict[str, Any], idx: int) -> dict[str, Any]:
            example["id"] = f"corpus-{example['song_name']}{example['line_indices'][0]}"
            return example

        def add_query_id(example: dict[str, Any], idx: int) -> dict[str, Any]:
            example["id"] = f"query-{example['song_name']}{example['line_indices'][0]}"
            return example

        # Create corpus
        corpus_ds = lang_ds.map(add_corpus_id, with_indices=True)
        corpus_ds = corpus_ds.select_columns(["id", corpus_column])
        corpus[lang][split] = corpus_ds

        # Create queries
        query_ds = lang_ds.map(add_query_id, with_indices=True)
        query_ds = query_ds.select_columns(["id", query_column])
        queries[lang][split] = query_ds

        # Build qrels efficiently
        qrels = {}
        qrel_groups = {}

        # Group by qrels_column
        for row in lang_ds:
            qrel_key = row[qrels_column]
            query_id = f"query-{row['song_name']}{row['line_indices'][0]}"
            corpus_id = f"corpus-{row['song_name']}{row['line_indices'][0]}"

            if qrel_key not in qrel_groups:
                qrel_groups[qrel_key] = {"queries": set(), "corpus": set()}

            qrel_groups[qrel_key]["queries"].add(query_id)
            qrel_groups[qrel_key]["corpus"].add(corpus_id)

        # Create cross-product within each group
        for group in qrel_groups.values():
            for query_id in group["queries"]:
                if query_id not in qrels:
                    qrels[query_id] = {}
                for corpus_id in group["corpus"]:
                    qrels[query_id][corpus_id] = 1

        relevant_docs[lang][split] = qrels

    return {
        lang: {
            split: RetrievalSplitData(
                corpus=corpus[lang][split],
                queries=queries[lang][split],
                relevant_docs=relevant_docs[lang][split],
                top_ranked=None,
            )
            for split in splits
        }
        for lang in langs
    }


class JamAltArtistA2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="JamAltArtistA2ARetrieval",
        description="Given audio clip of a song (query), retrieve all songs from the same artist in the Jam-Alt-Lines dataset",
        reference="https://huggingface.co/datasets/jamendolyrics/jam-alt-lines",
        dataset={
            "path": "mteb/jam-alt-lines",
            "revision": "e2d97afa7333eb489f1d451f76079d921be7a68f",
            "name": "pure",
        },
        type="Any2AnyRetrieval",
        category="a2a",
        modalities=["audio"],
        eval_splits=["test"],
        eval_langs=_EVAL_LANGS,
        main_score="ndcg_at_10",
        date=("2023-01-01", "2024-12-31"),
        domains=["Music"],
        task_subtypes=["Music Genre Classification"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{cifka_lyrics_2024,
  author = {Ond{\v{r}}ej C{\'{\i}}fka and
Hendrik Schreiber and
Luke Miner and
Fabian{-}Robert St{\"{o}}ter},
  booktitle = {Proceedings of the 25th International Society for
Music Information Retrieval Conference},
  doi = {10.5281/ZENODO.14877443},
  pages = {737--744},
  publisher = {ISMIR},
  title = {Lyrics Transcription for Humans: {A} Readability-Aware Benchmark},
  url = {https://doi.org/10.5281/zenodo.14877443},
  year = {2024},
}
""",
        prompt={
            "query": "Retrieve all songs created by the same artist as the following audio clip: {query}"
        },
        superseded_by="JamAltArtistA2ARetrieval.v2",
    )

    def load_data(self, **kwargs: Any):
        if self.data_loaded:
            return

        self.dataset = _load_jam_alt_data(
            splits=self.metadata.eval_splits,
            langs=self.hf_subsets,
            dataset_args=self.metadata.dataset,
            query_column="audio",
            corpus_column="audio",
            qrels_column="artist",
        )

        self.data_loaded = True


class JamAltArtistA2ARetrievalV2(JamAltArtistA2ARetrieval):
    ignore_identical_ids = True
    metadata = JamAltArtistA2ARetrieval.metadata.model_copy(
        update={
            "name": "JamAltArtistA2ARetrieval.v2",
            "description": JamAltArtistA2ARetrieval.metadata.description
            + ". Version 2 ignores the query's own clip. Most artists have only one song per "
            "language, so most relevant clips are other lines of the same song.",
            "adapted_from": ["JamAltArtistA2ARetrieval"],
            "superseded_by": None,
        }
    )

    def load_data(self, **kwargs: Any) -> None:
        if self.data_loaded:
            return

        super().load_data(**kwargs)
        for splits in self.dataset.values():
            for data in splits.values():
                # Queries and corpus are the same clips, so give them the same IDs.
                data["queries"] = data["corpus"]
                relevant_docs = {}
                for query_id, docs in data["relevant_docs"].items():
                    clip_id = f"corpus-{query_id.removeprefix('query-')}"
                    relevant_docs[clip_id] = {d: 1 for d in docs if d != clip_id}
                data["relevant_docs"] = relevant_docs


class JamAltLyricT2ARetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="JamAltLyricT2ARetrieval",
        description="From textual lyrics (query), retrieve corresponding audio clips of songs from the Jam-Alt-Lines dataset",
        reference="https://huggingface.co/datasets/jamendolyrics/jam-alt-lines",
        dataset={
            "path": "mteb/jam-alt-lines",
            "revision": "e2d97afa7333eb489f1d451f76079d921be7a68f",
            "name": "pure",
        },
        type="Any2AnyRetrieval",
        category="t2a",
        modalities=["text", "audio"],
        eval_splits=["test"],
        eval_langs=_EVAL_LANGS,
        main_score="ndcg_at_10",
        date=("2023-01-01", "2024-12-31"),
        domains=["Music"],
        task_subtypes=["Song Lyrics Retrieval"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{cifka_lyrics_2024,
  author = {Ond{\v{r}}ej C{\'{\i}}fka and
Hendrik Schreiber and
Luke Miner and
Fabian{-}Robert St{\"{o}}ter},
  booktitle = {Proceedings of the 25th International Society for
Music Information Retrieval Conference},
  doi = {10.5281/ZENODO.14877443},
  pages = {737--744},
  publisher = {ISMIR},
  title = {Lyrics Transcription for Humans: {A} Readability-Aware Benchmark},
  url = {https://doi.org/10.5281/zenodo.14877443},
  year = {2024},
}
""",
        prompt={"query": "Retrieve audio clip for the lyrics: {query}"},
    )

    def load_data(self, **kwargs: Any):
        if self.data_loaded:
            return

        self.dataset = _load_jam_alt_data(
            splits=self.metadata.eval_splits,
            langs=self.hf_subsets,
            dataset_args=self.metadata.dataset,
            query_column="text",
            corpus_column="audio",
            qrels_column="text",
        )

        self.data_loaded = True


class JamAltLyricA2TRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="JamAltLyricA2TRetrieval",
        description="From audio clips of songs (query), retrieve corresponding textual lyric from the Jam-Alt-Lines dataset",
        reference="https://huggingface.co/datasets/jamendolyrics/jam-alt-lines",
        dataset={
            "path": "mteb/jam-alt-lines",
            "revision": "e2d97afa7333eb489f1d451f76079d921be7a68f",
            "name": "pure",
        },
        type="Any2AnyRetrieval",
        category="a2t",
        modalities=["text", "audio"],
        eval_splits=["test"],
        eval_langs=_EVAL_LANGS,
        main_score="ndcg_at_10",
        date=("2023-01-01", "2024-12-31"),
        domains=["Music"],
        task_subtypes=["Song Lyrics Retrieval"],
        license="cc-by-nc-sa-4.0",
        annotations_creators="derived",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@inproceedings{cifka_lyrics_2024,
  author = {Ond{\v{r}}ej C{\'{\i}}fka and
Hendrik Schreiber and
Luke Miner and
Fabian{-}Robert St{\"{o}}ter},
  booktitle = {Proceedings of the 25th International Society for
Music Information Retrieval Conference},
  doi = {10.5281/ZENODO.14877443},
  pages = {737--744},
  publisher = {ISMIR},
  title = {Lyrics Transcription for Humans: {A} Readability-Aware Benchmark},
  url = {https://doi.org/10.5281/zenodo.14877443},
  year = {2024},
}
""",
        prompt={
            "query": "Retrieve textual lyric for the audio clips of songs: {query}"
        },
    )

    def load_data(self, **kwargs: Any):
        if self.data_loaded:
            return

        self.dataset = _load_jam_alt_data(
            splits=self.metadata.eval_splits,
            langs=self.hf_subsets,
            dataset_args=self.metadata.dataset,
            query_column="audio",
            corpus_column="text",
            qrels_column="text",
        )

        self.data_loaded = True
