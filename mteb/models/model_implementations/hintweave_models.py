from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta
from mteb.types import PromptType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput

_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_BASE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_MAX_TOKENS = 256
_SEPARATOR = " [SEP] "
_BATCH_SIZE = 32


class HintWeaveEncoder(AbsEncoder):
    """A query encoder paired with the original MiniLM passage tower.

    The query side starts from the same all-MiniLM-L6-v2 weights that
    built the frozen passage index, so only the query weights change
    and the existing index is used as-is. A query input is the
    conversation turns joined with " [SEP] " followed by the final
    question, encoded with the same tokenizer and 256-token window as
    the index pipeline. The question's token hidden states (the
    special tokens included) are averaged and L2-normalized into one
    384-d vector that is compared with cosine similarity against the
    frozen passage vectors.

    Both towers are loaded from the released ``model.safetensors`` with
    ``transformers`` and run on ``device``, so GPU evaluation uses the
    same weights as the fp32 ONNX export.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None,
        *,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        from transformers import AutoModel

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.query_model = (
            AutoModel.from_pretrained(model_name, revision=revision).to(device).eval()
        )
        self.passage_model = (
            AutoModel.from_pretrained(_BASE_MODEL, revision=_BASE_REVISION)
            .to(device)
            .eval()
        )
        self.tokenizer = Tokenizer.from_file(
            hf_hub_download(model_name, "tokenizer.json", revision=revision)
        )
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad = self.tokenizer.token_to_id("[PAD]")

    def _hidden(
        self, query: bool, ids: np.ndarray, attention: np.ndarray
    ) -> np.ndarray:
        import torch

        model = self.query_model if query else self.passage_model
        input_ids = torch.from_numpy(ids).to(self.device)
        attention_mask = torch.from_numpy(attention).to(self.device)
        with torch.no_grad():
            states = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=torch.zeros_like(input_ids),
            ).last_hidden_state
        return states.to(torch.float32).cpu().numpy()

    def _query(self, turns: list[str]) -> np.ndarray:
        if not turns or not turns[-1].strip() or any("[SEP]" in turn for turn in turns):
            raise ValueError(
                "Expected a nonempty final question and turns without literal [SEP]."
            )
        prefix = "".join(turn + _SEPARATOR for turn in turns[:-1])
        tokens = self.tokenizer.encode(prefix + turns[-1])
        keep = [0, *range(max(1, len(tokens.ids) - _MAX_TOKENS + 1), len(tokens.ids))]
        ids = np.array([[tokens.ids[i] for i in keep]], dtype=np.int64)
        pool = [
            tokens.special_tokens_mask[i] or tokens.offsets[i][1] > len(prefix)
            for i in keep
        ]
        states = self._hidden(True, ids, np.ones_like(ids))[0]
        pooled = states[np.asarray(pool, dtype=bool)].mean(axis=0)
        return (pooled / np.linalg.norm(pooled)).astype(np.float32)

    def _passages(self, texts: list[str]) -> np.ndarray:
        rows = []
        for tokens in self.tokenizer.encode_batch(texts):
            rows.append(
                [*tokens.ids[: _MAX_TOKENS - 1], tokens.ids[-1]]
                if len(tokens.ids) > _MAX_TOKENS
                else tokens.ids
            )
        ids = np.full((len(rows), max(map(len, rows))), self.pad, dtype=np.int64)
        attention = np.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            attention[i, : len(row)] = 1
        states = self._hidden(False, ids, attention)
        pooled = (states * attention[..., None]).sum(axis=1)
        return (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype(
            np.float32
        )

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        batches = []
        for batch in inputs:
            if prompt_type == PromptType.document:
                texts = list(batch["text"])
                for start in range(0, len(texts), _BATCH_SIZE):
                    batches.append(self._passages(texts[start : start + _BATCH_SIZE]))
            elif "conversation" in batch:
                batches.append(
                    np.stack(
                        [
                            self._query([turn["content"] for turn in conv])
                            for conv in batch["conversation"]
                        ]
                    )
                )
            else:
                batches.append(
                    np.stack([self._query([text]) for text in batch["text"]])
                )
        return np.concatenate(batches)


hintweave = ModelMeta(
    loader=HintWeaveEncoder,
    name="rohan21s/hintweave",
    revision="5f8c8e4b733dcf3a50ac93b713c8d44295ff63fc",
    release_date="2026-12-19",
    languages=["eng-Latn"],
    n_parameters=22_713_216,
    n_embedding_parameters=11_720_448,
    memory_usage_mb=91,
    max_tokens=256,
    embed_dim=384,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers"],
    reference="https://huggingface.co/rohan21s/hintweave",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"TopiOCQA", "TopiOCQAHardNegatives"},
    adapted_from=_BASE_MODEL,
)
