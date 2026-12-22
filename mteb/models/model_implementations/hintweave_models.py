from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
from datasets import Dataset

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta
from mteb.models.search_wrappers import SearchEncoderWrapper
from mteb.types import PromptType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import (
        Array,
        BatchedInput,
        CorpusDatasetType,
        EncodeKwargs,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )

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


class _CrossEncoder:
    """One stage of the cascade: a logit for each passage given the conversation.

    Reads ``[CLS] conversation [SEP] passage [SEP]``, the conversation newest turn first and cut
    to 128 tokens, the pair to 320. The pre-screen has a ``chat.onnx``, which reads the
    conversation once, and its ``model.onnx`` then takes only ``[CLS] passage [SEP]``.
    """

    _CONVERSATION_TOKENS = 128
    _PAIR_TOKENS = 320
    _BATCH = 32

    def __init__(
        self, model_name: str, revision: str | None, folder: str, *, prescreen: bool
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def path(file: str) -> str:
            return hf_hub_download(model_name, f"{folder}/{file}", revision=revision)

        available = ort.get_available_providers()
        providers = [
            p
            for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
            if p in available
        ]
        self.model = ort.InferenceSession(path("model.onnx"), providers=providers)
        self.chat = (
            ort.InferenceSession(path("chat.onnx"), providers=providers)
            if prescreen
            else None
        )
        self.tokenizer = Tokenizer.from_file(path("tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.cls, self.sep, self.pad = (
            self.tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]")
        )

    def _ids(self, text: str, limit: int) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids[:limit]

    def score(self, turns: Sequence[str], passages: Sequence[str]) -> np.ndarray:
        query = self._ids(" | ".join(reversed(turns)), self._CONVERSATION_TOKENS)
        limit = self._PAIR_TOKENS - len(query) - 3
        head = [self.cls] if self.chat else [self.cls, *query, self.sep]
        rows = [[*head, *self._ids(p, limit), self.sep] for p in passages]
        feed = {}
        if self.chat:
            chat_ids = np.array([[*query, self.sep]], dtype=np.int64)
            feed["states"] = self.chat.run(["states"], {"input_ids": chat_ids})[0]

        scores = np.empty(len(rows), dtype=np.float32)
        by_length = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        for start in range(0, len(rows), self._BATCH):
            batch = by_length[start : start + self._BATCH]
            width = len(rows[batch[-1]])
            ids = np.full((len(batch), width), self.pad, dtype=np.int64)
            for i, row in enumerate(batch):
                ids[i, : len(rows[row])] = rows[row]
            lengths = np.array([[len(rows[row])] for row in batch])
            feed["input_ids"] = ids
            feed["attention_mask"] = (np.arange(width) < lengths).astype(np.int64)
            if not self.chat:
                segment = np.arange(width) >= len(head)
                feed["token_type_ids"] = feed["attention_mask"] * segment
            scores[batch] = self.model.run(["logits"], feed)[0][:, 0]
        return scores


class HintWeaveCascade:
    """The full HintWeave search: the query encoder, a pre-screen and a reranker.

    1. ``rohan21s/hintweave`` retrieves 100 passages; those within 0.20 cosine of the first are kept.
    2. A 3-layer pre-screen scores them. Passages next to its best 10, and next to the first 3
       this search returned at each of the last 3 turns, join the pool if they are from the same
       article. This step can add passages that the first stage missed, so the search cannot be
       written as reranking a fixed candidate list.
    3. A 6-layer cross-encoder scores the pre-screen's best 24 and the first stage's first 8.

    Both scorers add ``14 * cosine``, and 1.75 for a passage from an article that came first at one
    of the last 3 turns. Earlier turns are searched from the conversation given in the query, so
    no other query is used.

    Neighbours need a numbered passage ID (``wiki:396``) and a title, ``Article`` or
    ``Article; Section``. Without them step 2 adds nothing. Given ``top_ranked`` candidates, only those are
    ranked, and neighbours and earlier turns are not used.

    The two scorers are published as ONNX. They run on CUDA if ``onnxruntime-gpu`` is installed
    on top of ``onnxruntime``, and on the CPU otherwise.
    """

    _DEPTH = 100
    _MARGIN = 0.20
    _NEIGHBOUR_SEEDS = 10
    _NEIGHBOUR_WIDTH = 5
    _EARLIER_TURNS = 3
    _KEEP = 24
    _FIRST = 8
    _COSINE_WEIGHT = 14.0
    _ARTICLE_BONUS = 1.75

    def __init__(
        self,
        model_name: str,
        revision: str | None,
        *,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.encoder = hintweave.load_model(device=device)
        self.first_stage = SearchEncoderWrapper(self.encoder)
        files = (hintweave.name, revision)
        self.prescreen = _CrossEncoder(*files, "reranker/prescreen", prescreen=True)
        self.reranker = _CrossEncoder(*files, "reranker", prescreen=False)

    def index(
        self,
        corpus: CorpusDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> None:
        """Index the corpus for the first stage and keep it for reading passages."""
        self.corpus = corpus
        self.rows = {doc_id: row for row, doc_id in enumerate(corpus["id"])}
        self.first_stage.index(
            corpus,
            task_metadata=task_metadata,
            hf_split=hf_split,
            hf_subset=hf_subset,
            encode_kwargs=encode_kwargs,
            num_proc=num_proc,
            **kwargs,
        )

    def search(
        self,
        queries: QueryDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        top_k: int,
        encode_kwargs: EncodeKwargs,
        top_ranked: TopRankedDocumentsType | None = None,
        num_proc: int | None = None,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Search the corpus, running each conversation's earlier turns first."""
        turns = {row["id"]: _turns(row["text"]) for row in queries}
        first_stage = {
            "task_metadata": task_metadata,
            "hf_split": hf_split,
            "hf_subset": hf_subset,
            "top_k": max(top_k, self._DEPTH),
            "encode_kwargs": encode_kwargs,
            "num_proc": num_proc,
            **kwargs,
        }
        if top_ranked is not None:
            found = self.first_stage.search(
                queries, top_ranked=top_ranked, **first_stage
            )
            ranked = {qid: self._rank(turns[qid], found[qid], None) for qid in turns}
        else:
            # Every conversation up to each of its questions, shortest first
            chats = sorted(
                {t[:end] for t in turns.values() for end in range(len(t), 0, -2)},
                key=len,
            )
            is_conversation = isinstance(queries[0]["text"], list)
            chat_queries = Dataset.from_dict(
                {
                    "id": [str(i) for i in range(len(chats))],
                    "text": [list(c) if is_conversation else c[0] for c in chats],
                }
            )
            found = self.first_stage.search(chat_queries, **first_stage)
            done: dict[tuple[str, ...], list[str]] = {}
            for i, chat in enumerate(chats):
                earlier = [
                    done[chat[:end]]
                    for end in range(len(chat) - 2, 0, -2)[: self._EARLIER_TURNS]
                ]
                done[chat] = self._rank(chat, found[str(i)], earlier)
            ranked = {qid: done[t] for qid, t in turns.items()}
        # The stages' scores are not comparable, so the rank is the score
        return {
            qid: {doc_id: 1 / rank for rank, doc_id in enumerate(ids[:top_k], start=1)}
            for qid, ids in ranked.items()
        }

    def _rank(
        self,
        turns: tuple[str, ...],
        found: dict[str, float],
        earlier: list[list[str]] | None,
    ) -> list[str]:
        """Order one conversation's passages; `earlier` has the last turns' rankings, latest first."""
        hits = sorted(found, key=lambda doc_id: -found[doc_id])
        if not hits:
            return []
        cosine = dict(found)
        pool = [
            doc_id
            for doc_id in hits[: self._DEPTH]
            if cosine[doc_id] >= cosine[hits[0]] - self._MARGIN
        ]
        firsts = [self._article(ids[0]) for ids in earlier or [] if ids]
        articles = list(dict.fromkeys(filter(None, firsts)))[:2]

        def score(model: _CrossEncoder, ids: list[str]) -> dict[str, float]:
            if not ids:
                return {}
            logits = model.score(turns, [self._passage(doc_id) for doc_id in ids])
            return {
                doc_id: float(logit)
                + self._COSINE_WEIGHT * cosine[doc_id]
                + self._ARTICLE_BONUS * (self._article(doc_id) in articles)
                for doc_id, logit in zip(ids, logits, strict=True)
            }

        screened = score(self.prescreen, pool)
        if earlier is not None:
            seeds = sorted(pool, key=lambda i: -screened[i])[: self._NEIGHBOUR_SEEDS]
            seeds += [i for ids in earlier for i in ids[: self._EARLIER_TURNS]]
            near = dict.fromkeys(n for s in seeds for n in self._neighbours(s))
            added = [doc_id for doc_id in near if doc_id not in screened]
            if added:
                query = self.encoder._query(list(turns))
                texts = [_document(self._row(doc_id)) for doc_id in added]
                cosine.update(
                    zip(added, self.encoder._passages(texts) @ query, strict=True)
                )
                screened |= score(self.prescreen, added)
        by_screen = sorted(screened, key=lambda doc_id: -screened[doc_id])
        picked = list(dict.fromkeys(by_screen[: self._KEEP] + pool[: self._FIRST]))
        final = score(self.reranker, picked)
        picked.sort(key=lambda doc_id: -final[doc_id])
        return list(dict.fromkeys(picked + by_screen + hits))

    def _row(self, doc_id: str) -> dict[str, str]:
        return self.corpus[self.rows[doc_id]]

    def _article(self, doc_id: str) -> str:
        return (self._row(doc_id).get("title") or "").split("; ")[0]

    def _passage(self, doc_id: str) -> str:
        row = self._row(doc_id)
        title = (row.get("title") or "").replace("; ", " | ", 1)
        return f"{title} {row['text']}".strip()

    def _neighbours(self, doc_id: str) -> list[str]:
        """Passages of the same article up to 5 numbers before or after this one."""
        number = re.search(r"\d+$", doc_id)
        article = self._article(doc_id)
        if number is None or not article:
            return []
        prefix, at = doc_id[: number.start()], int(number.group())
        width = self._NEIGHBOUR_WIDTH
        ids = (f"{prefix}{n}" for n in range(at - width, at + width + 1) if n != at)
        return [i for i in ids if i in self.rows and self._article(i) == article]


def _turns(text: str | list[str] | list[dict[str, str]]) -> tuple[str, ...]:
    if isinstance(text, str):
        return (text,)
    return tuple(t if isinstance(t, str) else t["content"] for t in text)


def _document(row: dict[str, str]) -> str:
    """The text the first stage encodes for a passage: its title, then its text."""
    return f"{row.get('title') or ''} {row['text']}".strip()


hintweave_cascade = ModelMeta(
    loader=HintWeaveCascade,
    name="rohan21s/hintweave-cascade",
    revision="5f8c8e4b733dcf3a50ac93b713c8d44295ff63fc",
    release_date="2026-12-19",
    languages=["eng-Latn"],
    model_type=["hybrid"],
    n_parameters=62_915_716,
    n_embedding_parameters=35_161_344,
    memory_usage_mb=252,
    max_tokens=256,
    embed_dim=384,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "ONNX"],
    reference="https://huggingface.co/rohan21s/hintweave",
    similarity_fn_name="cosine",
    use_instructions=False,
    training_datasets={"TopiOCQA", "TopiOCQAHardNegatives", "MSMARCO"},
    adapted_from="rohan21s/hintweave",
    extra_requirements_groups=["onnxruntime>=1.24.4,<2"],
)
