"""Token-level and listwise ranking for programming question titles."""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import re
from collections import Counter
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.model_implementations import makkzone_models
from mteb.models.model_implementations.makkzone_models import MakkzoneReranker
from mteb.models.model_meta import ModelMeta

if TYPE_CHECKING:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from torch import Tensor, nn
    from torch.utils.data import DataLoader

    from mteb.types import BatchedInput


def standard(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(0)) / np.maximum(x.std(0), 1e-6)


def tokens(s: str) -> set[str]:
    return set(re.findall(r"[\w]+(?:[.+#][\w+#]*)*", s.casefold()))


def lexical(q: str, docs: list[str]) -> np.ndarray:
    a = tokens(q)
    sets = list(map(tokens, docs))
    df = Counter(t for b in sets for t in b)

    def grams(s: str) -> set[str]:
        s = s.casefold()
        return {s[i : i + 3] for i in range(len(s) - 2)}

    u = grams(q)
    out = []
    for d, b in zip(docs, sets, strict=True):
        v = grams(d)
        common = a & b
        out.append(
            [
                len(d),
                len(b),
                len(common),
                len(common) / max(len(a | b), 1),
                len(common) / max(len(b), 1),
                sum(1 / df[t] for t in sorted(common)),
                len(u & v) / max(len(u | v), 1),
                len(u & v) / max(len(u), 1),
                sum(t.isupper() for t in d.split()),
                sum(c.isdigit() for c in d),
                d.endswith("?"),
                d.endswith("."),
                d.count(":"),
                len(q),
            ]
        )
    return np.array(out, float)


def words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.casefold())


def raw(q: str, docs: list[str], idf: dict[str, float]) -> np.ndarray:
    a = words(q)
    query = set(a)
    total = sum(idf.get(t, 13) for t in sorted(query))
    q2 = set(itertools.pairwise(a))
    extra = []
    for d in docs:
        b = words(d)
        counts = Counter(b)
        common = sorted(query.intersection(counts))
        weights = [idf.get(t, 13) for t in common]
        overlap = sum(weights)
        bm = sum(
            w * 2.2 * counts[t] / (counts[t] + 1.2 * (0.25 + 0.75 * len(b) / 9))
            for t, w in zip(common, weights, strict=True)
        )
        extra.append(
            [
                bm,
                overlap,
                overlap / max(total, 1),
                overlap / max(sum(idf.get(t, 13) for t in b), 1),
                max(weights, default=0),
                min(weights, default=0),
                len(q2.intersection(itertools.pairwise(b))),
                abs(len(a) - len(b)),
                len(d.split()),
                sum(t.isupper() for t in d),
                sum(t in "()[]{}<>." for t in d),
                "java" in counts,
                "android" in counts,
                d.lower().startswith("how"),
                d[:1].isupper(),
                len(set(b) - query),
            ]
        )
    x = np.column_stack([lexical(q, docs), extra])
    return np.column_stack([x, standard(x), x - x.max(0), x - x.min(0)])


def inputs(q: str, d: list[str], idf: dict[str, float]) -> np.ndarray:
    order = np.argsort(d, kind="stable")
    return raw(q, [d[i] for i in order], idf)[np.argsort(order)]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _tree_score(tree: list[list[Any]], row: np.ndarray) -> float:
    i = 0
    while not tree[i][5]:
        j, cut, left, right, _, _ = tree[i]
        i = left if float(row[j]) <= cut else right
    return tree[i][4]


def _fusion(
    params: dict[str, Any],
    prior: TfidfVectorizer,
    q: str,
    docs: list[str],
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    cross: np.ndarray,
    late: np.ndarray,
) -> np.ndarray:
    x = inputs(q, docs, params["idf"]).astype(np.float32)
    lex = np.array(
        [params["offset"] + sum(_tree_score(t, r) for t in params["trees"]) for r in x]
    )
    # The public history stores counts keyed by title digests, without raw titles.
    keys = {t: _digest(t) for t in docs}
    seen, hits = np.array([params["history"].get(keys[t], (0, 0)) for t in docs]).T
    links = [
        sum(
            params["links"].get(keys[min(t, u)] + keys[max(t, u)], 0)
            for u in docs
            if t != u
        )
        for t in docs
    ]
    propensity = prior.transform(docs) @ params["coef"] + params["intercept"]
    m, n = a[0].astype(float), b[0].astype(float)
    dense = np.column_stack([cross, lex, m @ a[1], n @ b[1]])
    rest = np.column_stack([m @ m.mean(0), n @ n.mean(0), propensity, late])
    features = np.column_stack(
        [
            standard(dense),
            cross / 3,
            lex / 3,
            np.log1p(hits),
            np.log1p(seen),
            links,
            standard(rest),
        ]
    )
    return features @ params["weights"]


def _load_head(path: str) -> nn.Module:
    import torch
    from safetensors.torch import load_file
    from torch import nn
    from torch.nn import functional as F

    def weighted(x: Tensor, w: Tensor) -> Tensor:
        return (x * w).sum(-1) / w.sum(-1).clamp_min(1e-6)

    class LateRanker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(384, 64, bias=False)
            self.importance = nn.Linear(384, 1)
            self.topic = nn.Linear(384, 24)
            self.classifier = nn.Sequential(
                nn.Linear(24 * 3 + 12, 48), nn.GELU(), nn.Dropout(0.1), nn.Linear(48, 1)
            )

        def forward(self, x: Tensor, ids: Tensor) -> Tensor:
            token = x[:, :, 1:]
            w = (ids[:, :, 1:] != 0).float() * torch.sigmoid(
                self.importance(token).squeeze(-1)
            )
            qmask = ids[:, :1, 1:] != 0
            dmask = ids[:, 1:, 1:] != 0
            exact = (
                (ids[:, :1, 1:, None] == ids[:, 1:, None, 1:])
                & qmask.unsqueeze(-1)
                & dmask.unsqueeze(-2)
            )
            features = []
            for z in (token, F.normalize(self.proj(token), dim=-1)):
                sim = z[:, :1] @ z[:, 1:].transpose(-2, -1)
                qm = sim.masked_fill(~dmask.unsqueeze(-2), -1.0).max(-1).values
                dm = sim.masked_fill(~qmask.unsqueeze(-1), -1.0).max(-2).values
                features.extend(
                    [
                        weighted(qm, w[:, :1]),
                        weighted(dm, w[:, 1:]),
                        weighted(qm, qmask.float()),
                        weighted(dm, dmask.float()),
                    ]
                )
            cls = x[:, :, 0]
            features.extend(
                [
                    weighted(exact.any(-1).float(), qmask.float()),
                    weighted(exact.any(-2).float(), dmask.float()),
                    (cls[:, :1] * cls[:, 1:]).sum(-1),
                    dmask.float().sum(-1) / (24 - 1),
                ]
            )
            topic = torch.tanh(self.topic(cls) * 5.0)
            q, d = topic[:, :1], topic[:, 1:]
            scalars = torch.stack(features, dim=-1)
            h = torch.cat([d, q * d, torch.abs(q - d), scalars * 4], dim=-1)
            return (
                self.classifier(h).squeeze(-1)
                + 5 * (features[4] + features[5])
                + 8 * features[10]
            )

    head = LateRanker()
    head.load_state_dict(load_file(path))
    return head.eval()


class MakkzoneStackReranker(MakkzoneReranker):
    """V31 reference implementation for complete candidate lists."""

    def __init__(
        self, model_name: str, revision: str | None = None, **kwargs: Any
    ) -> None:
        super().__init__(model_name, revision=revision, **kwargs)
        self.mteb_model_meta = makkzone_v31
        self._init_stack(model_name, revision or makkzone_v31.revision)

    def _init_stack(self, model_name: str, revision: str | None) -> None:
        import copy

        from huggingface_hub import hf_hub_download
        from sklearn.feature_extraction.text import TfidfVectorizer
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.cross_tok = AutoTokenizer.from_pretrained(
            model_name, revision=revision, subfolder="cross"
        )
        self.cross = (
            AutoModelForSequenceClassification.from_pretrained(
                model_name, revision=revision, subfolder="cross"
            )
            .eval()
            .to(self.device)
        )
        self.head = _load_head(
            hf_hub_download(model_name, "head.safetensors", revision=revision)
        ).to(self.device)
        self.token_model = self.encoders[1][1]
        if self.device.type == "mps":
            self.token_model = copy.deepcopy(self.token_model).half()
        with gzip.open(
            hf_hub_download(model_name, "features.json.gz", revision=revision),
            "rt",
            encoding="utf8",
        ) as f:
            self.params = json.load(f)
        self.params["coef"] = np.asarray(self.params["coef"])
        self.prior = TfidfVectorizer(
            vocabulary=self.params["vocabulary"],
            ngram_range=(1, 2),
            strip_accents="unicode",
            sublinear_tf=True,
        )
        self.prior.idf_ = np.asarray(self.params["tfidf"])

    def _tokens(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        import torch

        tokenizer = self.encoders[1][0]
        vectors = np.zeros((len(texts), 24, 384), np.float16)
        ids = np.zeros((len(texts), 24), np.int32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for start in range(0, len(order), 256):
            ix = order[start : start + 256]
            batch = tokenizer(
                [texts[i] for i in ix],
                truncation=True,
                max_length=24,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            h = self.token_model(**batch, output_hidden_states=True).hidden_states
            mixed = (h[8].float() + h[-1].float()) * 0.5
            mixed[:, 0] = h[-1][:, 0].float()
            width = mixed.shape[1]
            vectors[ix, :width] = (
                torch.nn.functional.normalize(mixed, dim=-1).half().cpu().numpy()
            )
            ids[ix, :width] = (
                batch.input_ids.masked_fill(
                    batch.input_ids == tokenizer.sep_token_id, 0
                )
                .cpu()
                .numpy()
            )
        return vectors, ids

    def _cross_scores(
        self,
        queries: dict[str, str],
        groups: dict[str, list[int]],
        documents: list[str],
    ) -> np.ndarray:
        pairs = [
            (queries[k], documents[j])
            for k, positions in groups.items()
            for j in positions
        ]
        logits = []
        for start in range(0, len(pairs), 192):
            batch = self.cross_tok(
                pairs[start : start + 192],
                max_length=48,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            ).to(self.device)
            logits.append(self.cross(**batch).logits.flatten().float().cpu().numpy())
        return np.concatenate(logits)

    def _rank_lists(
        self,
        queries: dict[str, str],
        groups: dict[str, list[int]],
        documents: list[str],
    ) -> np.ndarray:
        import torch

        if not documents:
            return np.empty(0)
        unique = list(dict.fromkeys(documents))
        index = {d: i for i, d in enumerate(unique)}
        dense = self._encode(unique)
        query_dense = self._encode(list(queries.values()), query=True)
        texts = list(dict.fromkeys([*queries.values(), *unique]))
        lookup = {t: i for i, t in enumerate(texts)}
        tokens = self._tokens(texts)
        cross = self._cross_scores(queries, groups, documents)
        scores = np.empty(len(documents))
        offset = 0
        for i, (key, positions) in enumerate(groups.items()):
            docs = [documents[j] for j in positions]
            ix = [index[t] for t in docs]
            idx = [lookup[queries[key]], *[lookup[t] for t in docs]]
            late = (
                self.head(
                    torch.from_numpy(tokens[0][idx])
                    .float()
                    .unsqueeze(0)
                    .to(self.device),
                    torch.from_numpy(tokens[1][idx]).unsqueeze(0).to(self.device),
                )[0]
                .cpu()
                .numpy()
            )
            scores[positions] = _fusion(
                self.params,
                self.prior,
                queries[key],
                docs,
                (dense[0][ix], query_dense[0][i]),
                (dense[1][ix], query_dense[1][i]),
                cross[offset : offset + len(ix)],
                late,
            )
            offset += len(ix)
        return scores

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
        with torch.inference_mode():
            return self._rank_lists(queries, groups, documents)


makkzone_v31 = ModelMeta(
    loader=MakkzoneStackReranker,
    name="makkzone/makkzone-reranker-v31",
    revision="cfedb6bfdb4339d57036b8f597591cdff0bfa550",
    reference="https://huggingface.co/makkzone/makkzone-reranker-v31",
    languages=["eng-Latn"],
    framework=["PyTorch"],
    max_tokens=192,
    n_parameters=651888443,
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
    # V31 directly trains on StackOverflowDupQuestions in addition to V27 exposure.
    training_datasets=set(makkzone_models.makkzone_reranker.training_datasets or [])
    | {"MSMARCO", "StackOverflowDupQuestions"},
)
