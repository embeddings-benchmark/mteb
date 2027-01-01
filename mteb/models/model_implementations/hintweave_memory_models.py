from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import (
        CorpusDatasetType,
        EncodeKwargs,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )

# The place of a message in its chat, as the titles of LMEB's dialogue tasks give it
_PLACE = re.compile(
    r"^(?:Data time: \d\d:\d\d [AP]M on [A-Z][a-z]+ \d\d [A-Z][a-z]+, \d{4} - )?"
    r"Session (\d+), Turn (\d+)(?: |$)"
)


class HintWeaveMemory:
    """Two-stage search over chat messages.

    1. A late-interaction encoder scores every candidate: each question token takes its best match in
       the message, and the score is the mean over question tokens.
    2. A cross-encoder reads the question with each of the best 50, and its score alone orders them.
       The start of the message before and after the candidate in the same session is added to it.

    The neighbours in step 2 can be messages that step 1 did not return, so the search cannot be
    written as reranking a fixed list of texts. Session and turn are read from the title. Texts without
    them are ranked without sessions: the neighbours are then the documents next to them in the input.
    """

    _QUERY_TOKENS = 64
    _DOCUMENT_TOKENS = 512
    _PAIR_TOKENS = 512
    _DEPTH = 50
    _NEIGHBOUR_CHARACTERS = 200
    _BATCH = 32
    _CACHED_FLOATS = 100_000_000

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
        from safetensors.torch import load_file
        from transformers import (
            AutoModel,
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        encoder: dict[str, Any] = {"revision": revision, "subfolder": "encoder"}
        reranker: dict[str, Any] = {"revision": revision, "subfolder": "reranker"}
        self.encoder = AutoModel.from_pretrained(
            model_name, add_pooling_layer=False, dtype=torch.float32, **encoder
        )
        self.encoder.to(self.device).eval()
        self.encoder_tokenizer = AutoTokenizer.from_pretrained(model_name, **encoder)
        projection = hf_hub_download(
            model_name, "encoder/projection.safetensors", revision=revision
        )
        self.projection = load_file(projection)["weight"].to(self.device)
        self.reranker = AutoModelForSequenceClassification.from_pretrained(
            model_name, dtype=torch.float32, **reranker
        )
        self.reranker.to(self.device).eval()
        self.reranker_tokenizer = AutoTokenizer.from_pretrained(model_name, **reranker)
        self._forget()

    def _forget(self) -> None:
        self.vectors: dict[str, torch.Tensor] = {}
        self.cached = 0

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
        """Keep the texts. Messages are encoded when a question first needs them."""
        self.texts = {
            row["id"]: f"{row.get('title') or ''} {row['text']}".strip()
            for row in corpus
        }
        self._forget()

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
        """Rank each question's candidates, or the whole corpus if there are none given."""
        import torch

        everything = tuple(self.texts)
        questions = {row["id"]: _question(row["text"]) for row in queries}
        candidates = {
            qid: everything
            if top_ranked is None
            else tuple(dict.fromkeys(top_ranked.get(qid) or ()))
            for qid in questions
        }
        # Questions about the same chat follow each other, so that its vectors are still cached
        order = sorted(questions, key=lambda qid: candidates[qid])
        with torch.inference_mode():
            return {
                qid: self._rank(questions[qid], candidates[qid], top_k) for qid in order
            }

    def _rank(self, question: str, ids: Sequence[str], top_k: int) -> dict[str, float]:
        if not ids:
            return {}
        texts = [self.texts[doc_id] for doc_id in ids]
        first = self._first_stage(question, ids)
        order = sorted(range(len(ids)), key=lambda row: -first[row])
        read, rest = order[: self._DEPTH], order[self._DEPTH :]
        scores = self._second_stage(question, self._with_neighbours(texts, read))
        ranking = sorted(zip(read, scores, strict=True), key=lambda pair: -pair[1])
        # What the second stage did not read keeps its order, below everything it did read
        floor = ranking[-1][1]
        ranking += [(row, floor - place) for place, row in enumerate(rest, start=1)]
        return {ids[row]: score for row, score in ranking[:top_k]}

    def _encode(self, texts: Sequence[str], *, is_query: bool) -> list[torch.Tensor]:
        """One unit-length vector for each token of each text."""
        import torch

        limit = self._QUERY_TOKENS if is_query else self._DOCUMENT_TOKENS
        marker = self.encoder_tokenizer.convert_tokens_to_ids(
            "[unused0]" if is_query else "[unused1]"
        )
        vectors: dict[int, torch.Tensor] = {}
        for rows in _batches(texts, self._BATCH):
            batch = self.encoder_tokenizer(
                [texts[row] for row in rows],
                truncation=True,
                max_length=limit - 1,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            ids, mask = batch["input_ids"], batch["attention_mask"]
            # The marker goes after [CLS]
            ids = torch.cat(
                [ids[:, :1], torch.full_like(ids[:, :1], marker), ids[:, 1:]], dim=1
            )
            mask = torch.cat([mask[:, :1], mask], dim=1)
            states = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            states = torch.nn.functional.normalize(states @ self.projection.T, dim=-1)
            for row, vector, keep in zip(rows, states, mask.bool(), strict=True):
                vectors[row] = vector[keep]
        return [vectors[row] for row in range(len(texts))]

    def _first_stage(self, question: str, ids: Sequence[str]) -> list[float]:
        import torch

        missing = [doc_id for doc_id in ids if doc_id not in self.vectors]
        if missing and self.cached > self._CACHED_FLOATS:
            self._forget()
            missing = list(ids)
        new = self._encode([self.texts[doc_id] for doc_id in missing], is_query=False)
        self.vectors.update(zip(missing, new, strict=True))
        self.cached += sum(vector.numel() for vector in new)

        query = self._encode([question], is_query=True)[0]
        scores: list[float] = []
        for start in range(0, len(ids), 256):
            block = [self.vectors[doc_id] for doc_id in ids[start : start + 256]]
            padded = torch.nn.utils.rnn.pad_sequence(block, batch_first=True)
            lengths = torch.tensor([len(v) for v in block], device=self.device)
            width = torch.arange(padded.shape[1], device=self.device)
            pairs = torch.einsum("ih,djh->dij", query, padded)
            pairs.masked_fill_((width[None] >= lengths[:, None])[:, None], -torch.inf)
            scores += pairs.amax(-1).mean(-1).tolist()
        return scores

    def _second_stage(self, question: str, texts: Sequence[str]) -> list[float]:
        scores = [0.0] * len(texts)
        for rows in _batches(texts, self._BATCH):
            batch = self.reranker_tokenizer(
                [question] * len(rows),
                [texts[row] for row in rows],
                truncation="longest_first",
                max_length=self._PAIR_TOKENS,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            logits = self.reranker(**batch).logits[:, 0].tolist()
            for row, logit in zip(rows, logits, strict=True):
                scores[row] = logit
        return scores

    def _with_neighbours(self, texts: Sequence[str], rows: Sequence[int]) -> list[str]:
        sessions: list[int | None] = []
        turns: list[int] = []
        bodies: list[str] = []
        for text in texts:
            place = _PLACE.match(text)
            sessions.append(int(place[1]) if place else None)
            turns.append(int(place[2]) if place else 0)
            bodies.append(text[place.end() :] if place else text)
        order = sorted(
            range(len(texts)), key=lambda row: (sessions[row] or 0, turns[row], row)
        )
        at = {row: position for position, row in enumerate(order)}

        def body(row: int, position: int) -> str:
            if not 0 <= position < len(order):
                return ""
            other = order[position]
            if sessions[other] != sessions[row]:
                return ""
            return bodies[other][: self._NEIGHBOUR_CHARACTERS]

        out = []
        for row in rows:
            before, after = body(row, at[row] - 1), body(row, at[row] + 1)
            text = texts[row]
            text += f" | Before: {before}" if before else ""
            text += f" | After: {after}" if after else ""
            out.append(text)
        return out


def _batches(texts: Sequence[str], size: int) -> list[list[int]]:
    """Rows in batches of similar length, longest first."""
    order = sorted(range(len(texts)), key=lambda row: -len(texts[row]))
    return [order[start : start + size] for start in range(0, len(order), size)]


def _question(text: str | list[str] | list[dict[str, str]]) -> str:
    if isinstance(text, str):
        return text
    return " ".join(t if isinstance(t, str) else t["content"] for t in text)


hintweave_memory = ModelMeta(
    loader=HintWeaveMemory,
    name="rohan21s/hintweave-memory",
    revision="1141be189e9524d9f2f87a548a4837421abf1bd2",
    release_date="2027-01-02",
    languages=["eng-Latn"],
    model_type=["hybrid"],
    n_parameters=65_280_385,
    n_embedding_parameters=31_061_760,
    memory_usage_mb=249,
    max_tokens=512,
    embed_dim=96,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/rohan21s/hintweave-memory",
    similarity_fn_name="MaxSim",
    use_instructions=False,
    training_datasets=None,  # not disclosed
    adapted_from="answerdotai/answerai-colbert-small-v1",
)
