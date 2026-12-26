"""Perplexity AI embedding models."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from tqdm.auto import tqdm

from mteb._create_dataloaders import create_dataloader
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    MultiVectorWrapper,
    SentenceTransformerEncoderWrapper,
)
from mteb.types import OutputDType, PromptType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    import torch
    from transformers import PreTrainedTokenizerBase

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import (
        CorpusDatasetType,
        EncodeKwargs,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )

langs = [
    "afr-Latn",
    "ara-Arab",
    "aze-Latn",
    "bel-Cyrl",
    "bul-Cyrl",
    "ben-Beng",
    "cat-Latn",
    "ceb-Latn",
    "ces-Latn",
    "cym-Latn",
    "dan-Latn",
    "deu-Latn",
    "ell-Grek",
    "eng-Latn",
    "spa-Latn",
    "est-Latn",
    "eus-Latn",
    "fas-Arab",
    "fin-Latn",
    "fra-Latn",
    "glg-Latn",
    "guj-Gujr",
    "heb-Hebr",
    "hin-Deva",
    "hrv-Latn",
    "hat-Latn",
    "hun-Latn",
    "hye-Armn",
    "ind-Latn",
    "isl-Latn",
    "ita-Latn",
    "jpn-Jpan",
    "jav-Latn",
    "kat-Geor",
    "kaz-Cyrl",
    "khm-Khmr",
    "kan-Knda",
    "kor-Hang",
    "kir-Cyrl",
    "lao-Laoo",
    "lit-Latn",
    "lav-Latn",
    "mkd-Cyrl",
    "mal-Mlym",
    "mon-Cyrl",
    "mar-Deva",
    "msa-Latn",
    "mya-Mymr",
    "nep-Deva",
    "nld-Latn",
    "nor-Latn",
    "nob-Latn",
    "nno-Latn",
    "pan-Guru",
    "pol-Latn",
    "por-Latn",
    "que-Latn",
    "ron-Latn",
    "rus-Cyrl",
    "sin-Sinh",
    "slk-Latn",
    "slv-Latn",
    "swa-Latn",
    "tam-Taml",
    "tel-Telu",
    "tha-Thai",
    "tgl-Latn",
    "tur-Latn",
    "ukr-Cyrl",
    "urd-Arab",
    "vie-Latn",
    "yor-Latn",
    "zho-Hans",
]

PERPLEXITY_CITATION = """@inproceedings{eslami_diffusion-pretrained_2026,
  address = {San Diego, California, USA},
  author = {Eslami, Sedigheh and Gaiduk, Maksim and Krimmel, Markus and Milliken, Louis Mark and Wang, Bo and Bykov, Denis},
  booktitle = {Proceedings of the 64th Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 6: Industry Track)},
  doi = {10.18653/v1/2026.acl-industry.69},
  editor = {Li, Yunyao and Rehm, Georg and Tu, Mei},
  isbn = {979-8-89176-394-4},
  month = {jul},
  pages = {990--1004},
  publisher = {Association for Computational Linguistics},
  title = {Diffusion-Pretrained Dense and Contextual Embeddings},
  url = {https://aclanthology.org/2026.acl-industry.69/},
  year = {2026},
}"""

pplx_embed_v1_0_6b = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="perplexity-ai/pplx-embed-v1-0.6b",
    loader_kwargs={"trust_remote_code": True},
    model_type=["dense"],
    languages=langs,
    open_weights=True,
    revision="1dc2ea99a948a2f17b103949ad02b0194a20c0a8",
    release_date="2026-02-11",
    n_parameters=596_049_920,
    n_embedding_parameters=155_582_464,
    memory_usage_mb=2274,
    embed_dim=1024,
    license="mit",
    max_tokens=32768,
    reference="https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch"],
    use_instructions=False,
    superseded_by=None,
    adapted_from="Qwen/Qwen3-0.6B",
    training_datasets={
        "MSMARCO",
        "MIRACLRetrieval",
        "NQ",
        "FiQA2018",
        "FEVER",
        "HotpotQA",
    },
    public_training_code=None,
    public_training_data=None,
    citation=PERPLEXITY_CITATION,
    extra_requirements_groups=["transformers<5"],
)

pplx_embed_v1_4b = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="perplexity-ai/pplx-embed-v1-4b",
    loader_kwargs={"trust_remote_code": True},
    model_type=["dense"],
    languages=langs,
    open_weights=True,
    revision="964a2aafe021f2bbda88ba17eb326eb849922435",
    release_date="2026-02-11",
    n_parameters=4_000_000_000,
    n_embedding_parameters=388_956_160,
    memory_usage_mb=15344,
    embed_dim=2560,
    license="mit",
    max_tokens=32768,
    reference="https://huggingface.co/perplexity-ai/pplx-embed-v1-4b",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch"],
    use_instructions=False,
    superseded_by=None,
    adapted_from="Qwen/Qwen3-4B",
    training_datasets={
        "MSMARCO",
        "MIRACLRetrieval",
        "NQ",
        "FiQA2018",
        "FEVER",
        "HotpotQA",
    },
    public_training_code=None,
    public_training_data=None,
    citation=PERPLEXITY_CITATION,
    extra_requirements_groups=["transformers<5"],
)

_PPLX_LATE_V2_CITATION = """
@misc{krimmel_pplx-embed-v2-late_2026,
      title={pplx-embed-v2-late Technical Report},
      author={Markus Krimmel and Louis Milliken and Ekaterina Glazkova and Maximilian Schall and Antoine Chaffin and Sedigheh Eslami and Jonas Golde and Denis Bykov and Claire Beamer and Jeremy Yang and Bo Wang},
      year={2026},
      eprint={2610.29523},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2610.29523},
}
"""

pplx_embed_v2_late_0_6b = ModelMeta(
    loader=MultiVectorWrapper,
    name="perplexity-ai/pplx-embed-v2-late-0.6b",
    model_type=["late-interaction"],
    modalities=["image", "text"],
    languages=langs,
    open_weights=True,
    revision="dd4e95b836a73f6f0c32e46ea127c0b86b02169e",
    release_date="2026-10-05",
    n_parameters=594_321_600,
    n_embedding_parameters=254_279_680,
    memory_usage_mb=2267,
    embed_dim=128,
    license="mit",
    max_tokens=4096,
    reference="https://huggingface.co/perplexity-ai/pplx-embed-v2-late-0.6b",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    framework=["Sentence Transformers", "PyTorch", "safetensors"],
    use_instructions=False,
    superseded_by=None,
    adapted_from="Qwen/Qwen3.5-0.8B",
    training_datasets=None,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=[
        "image",
        "sentence-transformers>=6",
        "transformers>=5.4.0",
    ],
    citation=_PPLX_LATE_V2_CITATION,
)

pplx_embed_v2_late_9b = ModelMeta(
    loader=MultiVectorWrapper,
    name="perplexity-ai/pplx-embed-v2-late-9b",
    model_type=["late-interaction"],
    modalities=["image", "text"],
    languages=langs,
    open_weights=True,
    revision="77e936a1b18ed2ac00b7c76fccd70dc6a1bb1c18",
    release_date="2026-10-05",
    n_parameters=8_392_695_024,
    n_embedding_parameters=1_017_118_720,
    memory_usage_mb=32016,
    embed_dim=128,
    license="mit",
    max_tokens=4096,
    reference="https://huggingface.co/perplexity-ai/pplx-embed-v2-late-9b",
    similarity_fn_name=ScoringFunction.MAX_SIM,
    framework=["Sentence Transformers", "PyTorch", "safetensors"],
    use_instructions=False,
    superseded_by=None,
    adapted_from="Qwen/Qwen3.5-9B",
    training_datasets=None,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=[
        "image",
        "sentence-transformers>=6",
        "transformers>=5.4.0",
    ],
    citation=_PPLX_LATE_V2_CITATION,
)


_BOUNDARY_RE = re.compile(
    r"(?:\n{2,}|[.!?]+[\"'”’\)\]]*(?=\s+|$)|[。！？]+[」』】）》\"'”’\)\]]*)"
)
_ABBREV_RE = re.compile(
    r"(?:\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|eg|ie|e\.g|i\.e|Fig|No|Vol)\.|(?:\b[A-Z]\.))$"
)


def _split_sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _BOUNDARY_RE.finditer(text):
        end = match.end()
        if _ABBREV_RE.search(text, max(start, end - 6), end):
            continue
        if not text[start:end].strip():
            continue
        spans.append((start, end))
        start = end
    if start < len(text):
        if spans and not text[start:].strip():
            spans[-1] = (spans[-1][0], len(text))
        else:
            spans.append((start, len(text)))
    return spans or [(0, len(text))]


def _split_oversized(
    text: str, tokenizer: PreTrainedTokenizerBase, chunk_size: int
) -> list[str]:
    offsets = tokenizer(
        text,
        add_special_tokens=False,
        split_special_tokens=True,
        return_offsets_mapping=True,
    )["offset_mapping"]
    if len(offsets) <= chunk_size:
        return [text]
    chunks: list[str] = []
    char_start = 0
    for i in range(chunk_size, len(offsets), chunk_size):
        cut = offsets[i][0]
        if cut <= char_start or cut >= len(text):
            continue
        piece = text[char_start:cut]
        if tokenizer.encode(piece, add_special_tokens=False, split_special_tokens=True):
            chunks.append(piece)
            char_start = cut
    tail = text[char_start:]
    if tail:
        if not chunks or tokenizer.encode(
            tail, add_special_tokens=False, split_special_tokens=True
        ):
            chunks.append(tail)
        else:
            chunks[-1] += tail
    return chunks or [text]


def _make_regex_chunker(
    tokenizer: PreTrainedTokenizerBase, chunk_size: int
) -> Callable[[str], list[str]]:
    def chunk(doc: str) -> list[str]:
        if not doc or not tokenizer.encode(
            doc, add_special_tokens=False, split_special_tokens=True
        ):
            return [" "]
        spans = _split_sentence_spans(doc)
        pieces = [doc[s:e] for s, e in spans]
        lengths = tokenizer(
            pieces,
            add_special_tokens=False,
            split_special_tokens=True,
            return_length=True,
        )["length"]

        out: list[str] = []
        cur_start: int | None = None
        cur_end = 0
        cur_tokens = 0
        for (s, e), n_tok in zip(spans, lengths, strict=True):
            if n_tok > chunk_size:
                if cur_start is not None and cur_tokens > 0:
                    out.append(doc[cur_start:cur_end])
                    cur_start, cur_tokens = None, 0
                span_start = cur_start if cur_start is not None else s
                cur_start, cur_tokens = None, 0
                out.extend(_split_oversized(doc[span_start:e], tokenizer, chunk_size))
                continue
            if (
                cur_start is not None
                and cur_tokens > 0
                and cur_tokens + n_tok > chunk_size
            ):
                out.append(doc[cur_start:cur_end])
                cur_start, cur_tokens = None, 0
            if cur_start is None:
                cur_start = s
            cur_end = e
            cur_tokens += n_tok
        if cur_start is not None:
            if cur_tokens > 0 or not out:
                out.append(doc[cur_start:cur_end])
            else:
                out[-1] += doc[cur_start:cur_end]
        return out or [doc]

    return chunk


class PplxContextSearchModel:
    """SearchProtocol wrapper for pplx-embed-v2-context models.

    Supports single-chunk (default) and multi-chunk retrieval for both page images
    (`image_chunks`) and text documents (`chunk_size` or a custom `text_chunker`),
    scoring documents via max cosine similarity over their chunks.
    """

    mteb_model_meta: ModelMeta

    def __init__(  # noqa: PLR0913
        self,
        model_name: str,
        revision: str | None = None,
        *,
        text_chunker: Callable[[str], list[str]] | None = None,
        chunk_size: int | None = None,
        image_chunks: int = 1,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        corpus_modality: Literal["auto", "image", "text"] = "auto",
        embed_dim: int | None = None,
        image_batch_size: int = 1,
        text_batch_size: int = 1,
        query_batch_size: int = 32,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        if text_chunker is not None and chunk_size is not None:
            raise ValueError("Specify at most one of text_chunker or chunk_size")
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if image_chunks <= 0:
            raise ValueError("image_chunks must be positive")
        if image_batch_size <= 0 or text_batch_size <= 0 or query_batch_size <= 0:
            raise ValueError("Batch sizes must be positive")
        if corpus_modality not in {"auto", "image", "text"}:
            raise ValueError(f"Unsupported corpus_modality: {corpus_modality}")

        import torch
        from transformers import AutoModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = (
            AutoModel.from_pretrained(
                model_name, revision=revision, trust_remote_code=True, **kwargs
            )
            .to(self.device)
            .eval()
        )
        self.embed_dim = embed_dim
        self.image_chunks = image_chunks
        self.corpus_modality = corpus_modality
        self.image_batch_size = image_batch_size
        self.text_batch_size = text_batch_size
        self.query_batch_size = query_batch_size
        self._image_kwargs = {
            k: v
            for k, v in (("min_pixels", min_pixels), ("max_pixels", max_pixels))
            if v is not None
        }
        if text_chunker is not None:
            self._chunk_text = text_chunker
        elif chunk_size is not None:
            self._chunk_text = _make_regex_chunker(self.model.tokenizer, chunk_size)
        else:
            self._chunk_text = lambda doc: [doc if doc.strip() else " "]

        self._doc_ids: list[str] = []
        self._chunk_vecs: torch.Tensor | None = None
        self._chunk_to_doc: torch.Tensor | None = None
        self._doc_ranges: dict[str, tuple[int, int]] = {}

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
        import torch

        modality = self._resolve_modality(corpus)
        show_progress = bool(encode_kwargs.get("show_progress_bar", True))
        doc_ids = list(corpus["id"])
        all_chunks: list[torch.Tensor] = []
        chunk_to_doc: list[int] = []
        doc_ranges: dict[str, tuple[int, int]] = {}
        offset = 0

        encoded_docs = tqdm(
            self._iter_encoded_corpus(corpus, modality),
            total=len(doc_ids),
            desc=f"Indexing {task_metadata.name}/{hf_subset}",
            disable=not show_progress,
        )
        for doc_idx, (doc_id, encoded) in enumerate(
            zip(doc_ids, encoded_docs, strict=True)
        ):
            vecs = self._normalize(encoded)
            n = vecs.shape[0]
            all_chunks.append(vecs)
            chunk_to_doc.extend([doc_idx] * n)
            doc_ranges[doc_id] = (offset, offset + n)
            offset += n

        self._doc_ids = doc_ids
        self._chunk_vecs = torch.cat(all_chunks, dim=0)
        self._chunk_to_doc = torch.tensor(chunk_to_doc, dtype=torch.long)
        self._doc_ranges = doc_ranges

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
        import torch

        if self._chunk_vecs is None or self._chunk_to_doc is None:
            raise ValueError("Index is empty; call index() before search()")

        loader = create_dataloader(
            queries,
            task_metadata=task_metadata,
            prompt_type=PromptType.query,
            batch_size=self.query_batch_size,
            num_proc=num_proc,
        )
        q_parts: list[torch.Tensor] = []
        for batch in loader:
            rows = self.model.encode_queries(
                [[q] for q in batch["text"]],
                batch_size=len(batch["text"]),
            )
            q_parts.append(self._normalize(np.concatenate(rows, axis=0)))
        q_vecs = torch.cat(q_parts, dim=0)
        q_ids = list(queries["id"])

        if top_ranked is not None:
            return self._rerank(q_ids, q_vecs, self._chunk_vecs, top_ranked, top_k)
        return self._score_all(
            q_ids, q_vecs, self._chunk_vecs, self._chunk_to_doc, top_k
        )

    def _resolve_modality(self, corpus: CorpusDatasetType) -> Literal["image", "text"]:
        cols = set(corpus.column_names)
        if self.corpus_modality == "auto":
            if "image" in cols:
                return "image"
            if "text" in cols:
                return "text"
            raise ValueError(
                f"Corpus has neither 'image' nor 'text' columns: {sorted(cols)}"
            )
        if self.corpus_modality not in cols:
            raise ValueError(
                f"Requested corpus_modality={self.corpus_modality!r} not in corpus columns {sorted(cols)}"
            )
        return self.corpus_modality

    def _iter_encoded_corpus(
        self, corpus: CorpusDatasetType, modality: Literal["image", "text"]
    ) -> Iterator[np.ndarray]:
        if modality == "image":
            img_col = corpus.select_columns(["image"])
            for start in range(0, len(corpus), self.image_batch_size):
                end = min(start + self.image_batch_size, len(corpus))
                imgs = [img_col[i]["image"].convert("RGB") for i in range(start, end)]
                yield from self.model.encode_images(
                    imgs,
                    batch_size=len(imgs),
                    chunks=self.image_chunks,
                    **self._image_kwargs,
                )
            return

        texts = corpus["text"]
        titles = corpus["title"] if "title" in corpus.column_names else None
        for start in range(0, len(corpus), self.text_batch_size):
            end = min(start + self.text_batch_size, len(corpus))
            chunked_batch = [
                self._chunk_text(
                    f"{titles[i]} {texts[i] or ''}".strip()
                    if titles is not None and titles[i]
                    else (texts[i] or "")
                )
                for i in range(start, end)
            ]
            yield from self.model.encode(
                chunked_batch, batch_size=len(chunked_batch), task="document"
            )

    def _normalize(self, vecs: np.ndarray) -> torch.Tensor:
        import torch
        import torch.nn.functional as F

        t = torch.as_tensor(vecs, dtype=torch.float32)
        if self.embed_dim is not None:
            if t.shape[-1] < self.embed_dim:
                raise ValueError(
                    f"Model output dim {t.shape[-1]} < requested embed_dim {self.embed_dim}"
                )
            t = t[:, : self.embed_dim]
        return F.normalize(t, p=2, dim=-1)

    def _rerank(
        self,
        q_ids: list[str],
        q_vecs: torch.Tensor,
        chunk_vecs: torch.Tensor,
        top_ranked: TopRankedDocumentsType,
        top_k: int,
    ) -> RetrievalOutputType:
        results: RetrievalOutputType = {}
        for q_idx, qid in enumerate(q_ids):
            q = q_vecs[q_idx]
            scored = {}
            for doc_id in top_ranked[qid]:
                s, e = self._doc_ranges[doc_id]
                scored[doc_id] = float((chunk_vecs[s:e] @ q).max().item())
            results[qid] = dict(
                sorted(scored.items(), key=lambda x: x[1], reverse=True)[:top_k]
            )
        return results

    def _score_all(
        self,
        q_ids: list[str],
        q_vecs: torch.Tensor,
        chunk_vecs: torch.Tensor,
        chunk_to_doc: torch.Tensor,
        top_k: int,
    ) -> RetrievalOutputType:
        import torch

        results: RetrievalOutputType = {}
        n_docs = len(self._doc_ids)
        k = min(top_k, n_docs)
        n_chunks = chunk_vecs.shape[0]
        chunk_block = 250_000

        for q_start in range(0, len(q_ids), 64):
            qb = q_vecs[q_start : q_start + 64].to(self.device)
            doc_scores = torch.full(
                (qb.shape[0], n_docs), float("-inf"), device=self.device
            )
            for c_start in range(0, n_chunks, chunk_block):
                c_end = min(c_start + chunk_block, n_chunks)
                cb = chunk_vecs[c_start:c_end].to(self.device)
                c2d = chunk_to_doc[c_start:c_end].to(self.device)
                chunk_scores = qb @ cb.T
                doc_scores.scatter_reduce_(
                    1,
                    c2d.unsqueeze(0).expand_as(chunk_scores),
                    chunk_scores,
                    reduce="amax",
                    include_self=True,
                )
            vals, idxs = torch.topk(doc_scores, k=k, dim=1)
            for row_i, qid in enumerate(q_ids[q_start : q_start + 64]):
                results[qid] = {
                    self._doc_ids[int(d)]: float(v)
                    for d, v in zip(
                        idxs[row_i].tolist(), vals[row_i].tolist(), strict=True
                    )
                }
        return results


_PPLX_CONTEXT_V2_CITATION = """
@misc{eslami_contextual_2026,
      title={Contextual Embeddings Beyond the Gold Chunk},
      author={Sedigheh Eslami and Markus Krimmel and William Barber and Antoine Chaffin and Maximilian Schall and Jonas Golde and Louis Milliken and Ekaterina Glazkova and Denis Bykov and Bo Wang},
      year={2026},
      eprint={2610.38854},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2610.38854},
}
"""

pplx_embed_v2_context_0_6b = ModelMeta(
    loader=PplxContextSearchModel,
    loader_kwargs=dict(dtype=OutputDType.BF16, attn_implementation="sdpa"),
    name="perplexity-ai/pplx-embed-v2-context-0.6b",
    model_type=["dense"],
    modalities=["image", "text"],
    languages=langs,
    open_weights=True,
    revision="91073e9a1fa6f797033647ee7acc6ff27aad77fb",
    release_date="2026-10-28",
    n_parameters=595_370_176,
    n_embedding_parameters=254_279_680,
    memory_usage_mb=2271,
    embed_dim=1024,
    license="mit",
    max_tokens=262144,
    reference="https://huggingface.co/perplexity-ai/pplx-embed-v2-context-0.6b",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=False,
    superseded_by=None,
    adapted_from="perplexity-ai/pplx-embed-v2-late-0.6b",
    training_datasets=None,
    public_training_code=None,
    public_training_data=None,
    output_dtypes=OutputDType.INT8,
    extra_requirements_groups=["pplx-embed-v2", "image"],
    citation=_PPLX_CONTEXT_V2_CITATION,
)

pplx_embed_v2_context_9b = ModelMeta(
    loader=PplxContextSearchModel,
    loader_kwargs=dict(dtype=OutputDType.BF16, attn_implementation="sdpa"),
    name="perplexity-ai/pplx-embed-v2-context-9b",
    model_type=["dense"],
    modalities=["image", "text"],
    languages=langs,
    open_weights=True,
    revision="dab89ff203fc943c4ca16e51c5882ff92790d758",
    release_date="2026-10-28",
    n_parameters=8_401_083_632,
    n_embedding_parameters=1_017_118_720,
    memory_usage_mb=32048,
    embed_dim=[2048, 1024],
    license="mit",
    max_tokens=262144,
    reference="https://huggingface.co/perplexity-ai/pplx-embed-v2-context-9b",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=False,
    superseded_by=None,
    adapted_from="perplexity-ai/pplx-embed-v2-late-9b",
    training_datasets=None,
    public_training_code=None,
    public_training_data=None,
    output_dtypes=OutputDType.INT8,
    extra_requirements_groups=["pplx-embed-v2", "image"],
    citation=_PPLX_CONTEXT_V2_CITATION,
)
