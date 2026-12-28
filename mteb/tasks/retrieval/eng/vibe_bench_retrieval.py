from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from datasets import Audio, Dataset
from huggingface_hub import snapshot_download

from mteb.abstasks.retrieval import AbsTaskRetrieval
from mteb.abstasks.retrieval_dataset_loaders import RetrievalSplitData
from mteb.abstasks.task_metadata import TaskMetadata


class VibeBenchRetrieval(AbsTaskRetrieval):
    metadata = TaskMetadata(
        name="VibeBenchRetrieval",
        description=(
            "VibeBench is a text-to-music retrieval benchmark pairing 500 real "
            "music requests (first messages from CPCD) with 1,831 Creative "
            "Commons 30-second music excerpts and LLM-graded relevance "
            "(Phi-4 grades rescaled with cut-points fitted on IncompeBench). "
            "Grader agreement with human-validated grades is kappa ~ 0.47, so "
            "VibeBench is intended as a secondary text-to-music benchmark."
        ),
        reference="https://huggingface.co/datasets/Divi19/vibebench",
        dataset={
            "path": "Divi19/vibebench",
            "revision": "259d6514489ef50927ca933a7f2ea006e368ac8b",
        },
        type="Any2AnyRetrieval",
        category="t2a",
        modalities=["text", "audio"],
        eval_splits=["test"],
        eval_langs=["eng-Latn"],
        main_score="ndcg_at_10",
        date=("2026-12-01", "2026-12-28"),
        domains=["Music"],
        task_subtypes=["Music Caption Retrieval"],
        license="cc-by-4.0",
        annotations_creators="LM-generated",
        dialect=[],
        sample_creation="found",
        bibtex_citation=r"""
@misc{ranjan_vibebench_2026,
  author = {Ranjan, Divieleisch},
  month = {dec},
  publisher = {Hugging Face},
  title = {VibeBench: A Text-to-Music Retrieval Benchmark for Searching Music by Vibe},
  url = {https://huggingface.co/datasets/Divi19/vibebench},
  year = {2026},
}
""",
        prompt={"query": "Retrieve music that matches the user's search query."},
    )

    def load_data(self, **kwargs: Any) -> None:
        if self.data_loaded:
            return

        import pyarrow.parquet as pq

        root = Path(
            snapshot_download(
                repo_id=self.metadata.dataset["path"],
                revision=self.metadata.dataset["revision"],
                repo_type="dataset",
            )
        )

        qrels: dict[str, dict[str, int]] = defaultdict(dict)
        qrels_path = root / "data" / "qrels_rescaled.tsv"
        with qrels_path.open(encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 4:
                    continue
                query_id, _, doc_id, score_str = parts[0], parts[1], parts[2], parts[3]
                score = int(score_str)
                if score > 0:
                    qrels[str(query_id)][str(doc_id)] = score

        queries_table = pq.read_table(root / "data" / "queries.parquet")
        q_ids_raw = queries_table["query_id"].to_pylist()
        q_texts_raw = queries_table["query"].to_pylist()
        q_ids: list[str] = []
        q_texts: list[str] = []
        for qid, qtext in zip(q_ids_raw, q_texts_raw, strict=True):
            qid_str = str(qid)
            if qid_str in qrels:
                q_ids.append(qid_str)
                q_texts.append(str(qtext))

        corpus_table = pq.read_table(root / "data" / "corpus.parquet")
        c_ids = [str(uid) for uid in corpus_table["uid"].to_pylist()]
        c_files = [str(root / rel_path) for rel_path in corpus_table["file"].to_pylist()]

        queries_ds = Dataset.from_dict({"id": q_ids, "text": q_texts})
        corpus_ds = Dataset.from_dict({"id": c_ids, "audio": c_files}).cast_column(
            "audio", Audio()
        )

        self.dataset = {
            "default": {
                "test": RetrievalSplitData(
                    corpus=corpus_ds,
                    queries=queries_ds,
                    relevant_docs=dict(qrels),
                    top_ranked=None,
                )
            }
        }
        self.data_loaded = True
