from __future__ import annotations

from datasets import Dataset

from mteb._create_dataloaders import create_dataloader
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models.model_implementations.qwen3_reranker import Qwen3RerankerWrapper
from mteb.types import PromptType


def test_qwen3_reranker_predict_does_not_duplicate_instruction_in_query() -> None:
    meta = MockRetrievalTask().metadata
    queries = Dataset.from_dict(
        {
            "id": ["q1", "q2"],
            "text": ["What causes ocean tides?", "How does photosynthesis work?"],
            "instruction": [
                "Retrieve scientific explanations.",
                "Find textbook definitions.",
            ],
        }
    )
    docs = Dataset.from_dict(
        {
            "id": ["d1", "d2"],
            "text": [
                "Gravitational pull of the moon.",
                "Conversion of light energy into chemical energy.",
            ],
        }
    )

    inputs1 = create_dataloader(
        queries, task_metadata=meta, prompt_type=PromptType.query, batch_size=2
    )
    inputs2 = create_dataloader(
        docs, task_metadata=meta, prompt_type=PromptType.document, batch_size=2
    )

    captured_pairs: list[str] = []
    reranker = object.__new__(Qwen3RerankerWrapper)
    reranker.process_inputs = lambda pairs: captured_pairs.extend(pairs) or {}
    reranker.compute_logits = lambda _inputs: [0.9, 0.8]

    scores = reranker.predict(
        inputs1,
        inputs2,
        task_metadata=meta,
        hf_split="test",
        hf_subset="default",
        show_progress_bar=False,
    )

    assert scores.tolist() == [0.9, 0.8]
    assert captured_pairs == [
        (
            "<Instruct>: Retrieve scientific explanations.\n"
            "<Query>: What causes ocean tides?\n"
            "<Document>: Gravitational pull of the moon."
        ),
        (
            "<Instruct>: Find textbook definitions.\n"
            "<Query>: How does photosynthesis work?\n"
            "<Document>: Conversion of light energy into chemical energy."
        ),
    ]


def test_qwen3_reranker_predict_falls_back_to_text_without_query_column() -> None:
    meta = MockRetrievalTask().metadata
    queries = Dataset.from_dict({"id": ["q1"], "text": ["Plain query"]})
    docs = Dataset.from_dict({"id": ["d1"], "text": ["Plain doc"]})

    inputs1 = create_dataloader(queries, task_metadata=meta, batch_size=2)
    inputs2 = create_dataloader(docs, task_metadata=meta, batch_size=2)

    captured_pairs: list[str] = []
    reranker = object.__new__(Qwen3RerankerWrapper)
    reranker.process_inputs = lambda pairs: captured_pairs.extend(pairs) or {}
    reranker.compute_logits = lambda _inputs: [0.5]

    reranker.predict(
        inputs1,
        inputs2,
        task_metadata=meta,
        hf_split="test",
        hf_subset="default",
        show_progress_bar=False,
    )

    assert captured_pairs == [
        (
            "<Instruct>: Given the user query, retrieval the relevant passages\n"
            "<Query>: Plain query\n"
            "<Document>: Plain doc"
        )
    ]
