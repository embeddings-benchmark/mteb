"""makkzone-reranker V27. Supply the whole candidate set for each query."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.types import BatchedInput

from mteb.models.model_implementations import bge_models, yuan_models_en
from mteb.models.model_meta import ModelMeta

YUAN = ("IEITYuan/Yuan-embedding-2.0-en", "b2fd15da3bcae3473c8529593825c15068f09fce")
BGE = ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
PROMPTS = (
    "Instruct: Retrieve duplicate questions from the forum\nQuery:",
    "Represent this sentence for searching relevant passages: ",
)


def _fuse(yuan: np.ndarray, bge: np.ndarray) -> np.ndarray:
    """Standardize each channel within the list and weight by its top-five gap."""
    x = np.column_stack((yuan, bge)).astype(float)
    if not len(x) or x.shape[1] != 2 or not np.isfinite(x).all():
        raise ValueError("Expected two nonempty finite vectors")
    z = (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)
    k = min(5, len(z))
    gap = z.max(0) - np.partition(z, -k, axis=0)[-k]
    return z @ (np.array([0.8, 1 - 0.8]) * (1 + 0.75 * np.minimum(gap, 2)))


class MakkzoneReranker:
    """Rerank each complete list with the frozen Yuan and BGE title scorer.

    Reference: https://huggingface.co/makkzone/makkzone-reranker
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        batch_size: int = 128,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.mteb_model_meta = makkzone_reranker
        self.device = torch.device(
            device
            or (
                "cuda"
                if torch.cuda.is_available()
                else "mps"
                if torch.backends.mps.is_available()
                else "cpu"
            )
        )
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.encoders = []
        for i, (source, commit) in enumerate((YUAN, BGE)):
            tok = AutoTokenizer.from_pretrained(
                source, padding_side="right", revision=commit
            )
            dtype = (
                torch.bfloat16
                if i == 0 and self.device.type == "mps"
                else torch.float32
            )
            model = (
                AutoModel.from_pretrained(source, dtype=dtype, revision=commit)
                .to(self.device)
                .eval()
            )
            self.encoders.append((tok, model))

    def _encode(self, texts: list[str], *, query: bool = False) -> list[np.ndarray]:
        import torch

        vectors = []
        for i, (tok, model) in enumerate(self.encoders):
            inputs = [PROMPTS[i] + t for t in texts] if query else texts
            tokens = tok(
                inputs, truncation=True, max_length=192, return_attention_mask=False
            )
            order = sorted(
                range(len(inputs)),
                key=lambda j: len(tokens["input_ids"][j]) if i == 0 else len(inputs[j]),
            )
            result = np.empty((len(inputs), model.config.hidden_size), np.float32)
            for start in range(0, len(order), self.batch_size):
                ix = order[start : start + self.batch_size]
                batch = tok.pad(
                    {k: [v[j] for j in ix] for k, v in tokens.items()},
                    padding=True,
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                ).to(self.device)
                if i == 0:
                    ends = batch.attention_mask.sum(1) - 1
                    if ends.min() < 0:
                        raise ValueError("Empty input")
                    h = model(**batch, use_cache=False).last_hidden_state
                    h = h[torch.arange(len(ix), device=self.device), ends]
                else:
                    h = model(**batch).last_hidden_state[:, 0]
                result[ix] = (
                    torch.nn.functional.normalize(h.float(), dim=1).cpu().numpy()
                )
            vectors.append(result)
        return tuple(vectors)

    def predict(
        self,
        inputs1: DataLoader[BatchedInput],
        inputs2: DataLoader[BatchedInput],
        **kwargs: Any,
    ) -> np.ndarray:
        """Keep query boundaries across batches, even for repeated query text."""
        import torch

        queries: dict[str, str] = {}
        groups: dict[str, list[int]] = {}
        position = 0
        for batch in inputs1:
            for qid, text in zip(batch["id"], batch["text"], strict=True):
                key = str(qid)
                queries[key] = text
                groups.setdefault(key, []).append(position)
                position += 1
        documents = [text for batch in inputs2 for text in batch["text"]]
        if position != len(documents):
            raise ValueError("Expected one document per query row")
        lookup = dict.fromkeys(documents)
        indices = {text: i for i, text in enumerate(lookup)}
        with torch.inference_mode():
            yuan, bge = self._encode(list(lookup))
            qy, qb = self._encode(list(queries.values()), query=True)
        scores = np.empty(len(documents))
        for i, positions in enumerate(groups.values()):
            ix = [indices[documents[j]] for j in positions]
            scores[positions] = _fuse(yuan[ix] @ qy[i], bge[ix] @ qb[i])
        return scores


makkzone_reranker = ModelMeta(
    loader=MakkzoneReranker,
    name="makkzone/makkzone-reranker",
    revision="565ee20afaa3afd1c1b97eef1da8207e1af7c12d",
    reference="https://huggingface.co/makkzone/makkzone-reranker",
    languages=["eng-Latn"],
    framework=["PyTorch"],
    max_tokens=192,
    n_parameters=629136512,
    use_instructions=True,
    model_type=["cross-encoder"],
    extra_requirements_groups=["transformers==4.57.6"],
    release_date="2026-12-27",
    memory_usage_mb=None,
    license=None,
    open_weights=None,
    embed_dim=None,
    similarity_fn_name=None,
    public_training_code=None,
    public_training_data=None,
    training_datasets=set(bge_models.bge_small_en_v1_5.training_datasets or [])
    | set(yuan_models_en.yuan_embedding_2_en.training_datasets or [])
    | {"StackOverflowDupQuestions", "AskUbuntuDupQuestions", "SciDocsRR"},
)
