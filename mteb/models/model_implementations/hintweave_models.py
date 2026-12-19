from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta
from mteb.types import PromptType

if TYPE_CHECKING:
    from onnxruntime import InferenceSession
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs

_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_BASE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_MAX_TOKENS = 256
_SEPARATOR = " [SEP] "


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

    The released weights are shipped as ONNX (fp32 and int8) without
    GPU EP support; this loader runs on the CPU execution provider only.
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None,
        *,
        device: str | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> None:
        if device not in {None, "cpu"}:
            raise ValueError("The HintWeave MTEB ONNX loader supports device='cpu'.")
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(
            hf_hub_download(model_name, "tokenizer.json", revision=revision)
        )
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad = self.tokenizer.token_to_id("[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.query_session = ort.InferenceSession(
            hf_hub_download(model_name, "onnx/fp32/model.onnx", revision=revision),
            options,
            providers=["CPUExecutionProvider"],
        )
        self.passage_session = ort.InferenceSession(
            hf_hub_download(_BASE_MODEL, "onnx/model.onnx", revision=_BASE_REVISION),
            options,
            providers=["CPUExecutionProvider"],
        )

    @staticmethod
    def _hidden(
        session: InferenceSession, ids: np.ndarray, attention: np.ndarray
    ) -> np.ndarray:
        feed = {
            "input_ids": ids,
            "attention_mask": attention,
            "token_type_ids": np.zeros_like(ids),
        }
        return session.run(["last_hidden_state"], feed)[0].astype(np.float64)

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
        states = self._hidden(self.query_session, ids, np.ones_like(ids))[0]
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
        states = self._hidden(self.passage_session, ids, attention)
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
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        batches = []
        for batch in inputs:
            if prompt_type == PromptType.document:
                batches.append(self._passages(batch["text"]))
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
    revision="15641f476b8978dfc61d0c9960bd12fd942fa607",
    release_date="2026-12-13",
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
    framework=["ONNX"],
    reference="https://huggingface.co/rohan21s/hintweave",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"TopiOCQA", "TopiOCQAHardNegatives"},
    adapted_from=_BASE_MODEL,
    extra_requirements_groups=["onnxruntime>=1.24.4,<2"],
)
