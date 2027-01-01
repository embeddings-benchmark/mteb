"""Total Recall Dual 16B text retrieval encoder."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import OutputDType, PromptType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import BatchedInput

OCTEN_PREDEFINED_PROMPTS: dict[str, str] = {
    "AILACasedocs": "Given a legal case scenario, retrieve the most relevant case documents",
    "AILAStatutes": "Given a legal scenario, retrieve the most relevant statute documents",
    "LegalQuAD": "Given a legal question, retrieve relevant legal documents that answer the question",
    "LegalSummarization": "Given a query, retrieve relevant legal documents for summarization",
    "AppsRetrieval": "Given a query about mobile applications, retrieve relevant app information",
    "HumanEvalRetrieval": "Given a code problem description, retrieve relevant code examples",
    "MBPPRetrieval": "Given a programming problem description, retrieve relevant code solutions",
    "DS1000Retrieval": "Given a data science problem, retrieve relevant code snippets",
    "FreshStackRetrieval": "Given a programming question, retrieve relevant Stack Overflow posts",
    "FinQARetrieval": "Given a financial question, retrieve relevant financial documents",
    "FinanceBenchRetrieval": "Given a financial query, retrieve relevant financial information",
    "HC3FinanceRetrieval": "Given a finance-related query, retrieve relevant documents",
    "CUREv1": "Given a medical query, retrieve relevant clinical documents",
    "ChatDoctorRetrieval": "Given a medical question, retrieve relevant medical information",
    "WikiSQLRetrieval": "Given a natural language query, retrieve relevant SQL examples",
    "MIRACLRetrievalHardNegatives": "Given a question, retrieve Wikipedia passages that answer the question",
    "SWEbenchCodeRetrieval": "Given a software issue description, retrieve relevant source code files",
    "SWEBenchPlusPlusRetrieval": "Given a software issue description, retrieve relevant source code files",
    "SWEBenchLiveRetrieval": "Given a software issue description, retrieve relevant source code files",
    "SWEPolyBenchRetrieval": "Given a software issue description, retrieve relevant source code files",
    "SwingBenchRetrieval": "Given a software issue description, retrieve relevant source code files",
}
OCTEN_DEFAULT_QUERY_INST = (
    "Given a web search query, retrieve relevant passages that answer the query"
)


_FIN_TERMS = (
    "million",
    "billion",
    "revenue",
    "income",
    "fiscal",
    "ratio",
    "10-k",
    "balance sheet",
    "cash flow",
    "shares",
    "operating",
    "dividend",
    "expense",
    "liabilit",
    "asset",
    "percentage",
    "quarter",
    "earnings",
    "tax",
)
_ALGO_TERMS = (
    "write a function",
    "write a python",
    "write a program",
    "def ",
    "return ",
    "-----input-----",
    "-----output-----",
    "constraints:",
    "example 1:",
    "stdin",
    "stdout",
    "import numpy",
    "import pandas",
    "<code>",
    "begin solution",
    "dataframe",
    "plt.",
    "np.",
    "pd.",
    "scipy",
    "sklearn",
    "torch.",
)
_HOWTO_TERMS = (
    "how do i",
    "how to ",
    "how can i",
    "is there a way",
    "i am trying to",
    "i'm trying to",
    "i've tried",
    "i have tried",
    "throws an error",
    "getting an error",
    "traceback",
    "documentation",
    "best practice",
    "why does ",
)
_LEGAL_EN_TERMS = (
    "section ",
    "statute",
    "act,",
    " act ",
    "court",
    "appellant",
    "respondent",
    "plaintiff",
    "defendant",
    "petitioner",
    "clause",
    "contract",
    "tribunal",
    "counsel",
    "judgment",
    "prosecution",
    "offence",
    "constitutional",
    "whereas",
    "article ",
    "jurisdiction",
    "appeal",
    "accused",
    "convicted",
)
_MED_TERMS = (
    "patient",
    "doctor",
    "symptom",
    "diagnosis",
    "treatment",
    "hospital",
    "clinical",
    "medical",
    "disease",
    "therapy",
    "syndrome",
    "pain",
    "dose",
)


def extract_surface_features_v62(texts: list[str]) -> np.ndarray:
    """14 universal task-agnostic query content/structural features (zero task metadata)."""
    feats = np.zeros((len(texts), 14), dtype=np.float32)
    for i, raw in enumerate(texts):
        s = str(raw or "")
        n = max(1, len(s))
        head = s[:4000]
        nh = max(1, len(head))
        low = head.lower()

        algo_hits = sum(1 for w in _ALGO_TERMS if w in low)
        sql_hit = (
            1.0
            if any(
                w in low
                for w in (
                    "select ",
                    "database:",
                    "table ",
                    "columns:",
                    "where ",
                    "group by",
                )
            )
            else 0.0
        )

        feats[i, 0] = min(1.0, math.log1p(n) / math.log1p(8000))
        feats[i, 1] = min(1.0, max(0.0, (n - 550.0) / 1400.0))
        feats[i, 2] = min(1.0, sum(1 for c in head if ord(c) > 127) * 8.0 / nh)
        feats[i, 3] = min(
            1.0, sum(1 for c in head if 0x00C0 <= ord(c) <= 0x024F) * 15.0 / nh
        )
        feats[i, 4] = min(1.0, sum(1 for c in head if c.isdigit()) * 6.0 / nh)
        feats[i, 5] = min(
            1.0,
            (sum(1 for c in head if c in "$%€£¥") * 18.0 / nh)
            + 0.25 * sum(1 for w in _FIN_TERMS if w in low),
        )
        feats[i, 6] = min(1.0, sum(1 for c in head if c in "{}[]();=_<>`\\") * 8.0 / nh)
        feats[i, 7] = min(1.0, 0.35 * algo_hits)
        feats[i, 8] = min(
            1.0,
            0.45
            * sum(1 for w in _HOWTO_TERMS if w in low)
            * (1.0 if algo_hits == 0 else 0.35),
        )
        feats[i, 9] = sql_hit
        feats[i, 10] = min(1.0, 0.28 * sum(1 for w in _LEGAL_EN_TERMS if w in low))
        feats[i, 11] = min(1.0, 0.35 * sum(1 for w in _MED_TERMS if w in low))
        feats[i, 12] = min(1.0, head.count("\n") / max(1.0, math.log1p(nh) * 3.0))
        feats[i, 13] = 1.0 if ("?" in s[-160:] and n < 1200) else 0.0
    return feats


def extract_cone_geometry_features(
    u1_raw: np.ndarray, u2_raw: np.ndarray, mu1_q: np.ndarray, mu2_q: np.ndarray
) -> np.ndarray:
    if len(u1_raw) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    m1 = mu1_q / max(float(np.linalg.norm(mu1_q)), 1e-8)
    m2 = mu2_q / max(float(np.linalg.norm(mu2_q)), 1e-8)
    c1 = (u1_raw @ m1).astype(np.float32)
    c2 = (u2_raw @ m2).astype(np.float32)
    n1 = np.linalg.norm(u1_raw - mu1_q[None, :], axis=1).astype(np.float32)
    n2 = np.linalg.norm(u2_raw - mu2_q[None, :], axis=1).astype(np.float32)
    return np.stack([c1, c2, n1, n2], axis=1).astype(np.float32)


def linear_w1_to_unit_power_g1_np(w1: np.ndarray) -> np.ndarray:
    w2 = 1.0 - w1
    denom = np.maximum(w1 * w1 + w2 * w2, 1e-12)
    return ((w1 * w1) / denom).astype(np.float32)


def l2_center_norm(u: np.ndarray, mu: np.ndarray, beta: float) -> np.ndarray:
    if beta <= 1e-6:
        return u
    shifted = u - (beta * mu[None, :]).astype(np.float32)
    nrm = np.maximum(np.linalg.norm(shifted, axis=1, keepdims=True), 1e-8)
    return (shifted / nrm).astype(np.float32)


class TotalRecallDual16B(AbsEncoder):
    """Combine two normalized towers using the published query gate."""

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from sentence_transformers import SentenceTransformer
        from torch import nn
        from torch.nn import functional as F

        class QueryContentGateV62(nn.Module):
            """Predicts linear Z-score Tower-1 weight `w_1(q) in [w_min, 1 - w_min]` from `[u1_c, drop50(u2_c), feat18]`."""

            def __init__(self, w_min: float = 0.06):
                super().__init__()
                self.w_min = w_min
                self.drop_u1 = nn.Dropout(0.25)
                self.drop_u2 = nn.Dropout(0.50)
                self.p1 = nn.Linear(4096, 48)
                self.p2 = nn.Linear(4096, 32)
                self.n1 = nn.LayerNorm(48)
                self.n2 = nn.LayerNorm(32)
                self.ns = nn.LayerNorm(18)
                self.fc1 = nn.Linear(48 + 32 + 18, 48)
                self.drop_h = nn.Dropout(0.20)
                self.fc2 = nn.Linear(48, 1)

            def forward_logit(
                self, u1_c: torch.Tensor, u2_c: torch.Tensor, feat18: torch.Tensor
            ) -> torch.Tensor:
                h1 = self.n1(F.silu(self.p1(self.drop_u1(u1_c))))
                h2 = self.n2(F.silu(self.p2(self.drop_u2(u2_c))))
                hs = self.ns(feat18)
                h = F.silu(self.fc1(torch.cat([h1, h2, hs], dim=-1)))
                return self.fc2(self.drop_h(h)).squeeze(-1)

            def forward_w1(
                self,
                u1_c: torch.Tensor,
                u2_c: torch.Tensor,
                feat18: torch.Tensor,
                temp: float = 1.0,
            ) -> torch.Tensor:
                logit = self.forward_logit(u1_c, u2_c, feat18) / max(temp, 1e-3)
                return self.w_min + (1.0 - 2.0 * self.w_min) * torch.sigmoid(logit)

        path = hf_hub_download(model, "dual_2tower_v62_gate.pt", revision=revision)
        # The published checkpoint stores the four centroids as NumPy arrays.
        with torch.serialization.safe_globals(
            [
                np.ndarray,
                np.dtype,
                np._core.multiarray._reconstruct,
                np.dtypes.Float32DType,
            ]
        ):
            self.cfg = torch.load(path, map_location="cpu", weights_only=True)
        self.gate = QueryContentGateV62(self.cfg["w_min"])
        self.gate.load_state_dict(self.cfg["gate_state_dict"])
        self.gate.eval()
        options = {"dtype": torch.bfloat16, "attn_implementation": "sdpa"}
        self.first = SentenceTransformer(
            "minimodels-ai/Total-Recall-8B",
            revision="de5fdcc5fbab7345344aed0e423eefc5817647dc",
            device=device,
            model_kwargs=options.copy(),
            processor_kwargs={"padding_side": "left"},
        )
        self.first.max_seq_length = 4096
        self.first.tokenizer.padding_side = "left"
        self.second = SentenceTransformer(
            "Octen/Octen-Embedding-8B",
            revision="88695e4f8ed87b4ce08df2fea6ff25bfe0f9875b",
            device=device,
            model_kwargs=options.copy(),
        )
        self.second.max_seq_length = 18480

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Encode each batch with the prompts and centering used in v6.2."""
        is_q = prompt_type == PromptType.query
        prompt = task_metadata.prompt
        if isinstance(prompt, dict):
            prompt = prompt.get("query") or next(iter(prompt.values()), None)
        inst = (
            OCTEN_PREDEFINED_PROMPTS.get(task_metadata.name)
            or prompt
            or OCTEN_DEFAULT_QUERY_INST
        )
        outputs = []
        for batch in inputs:
            texts = list(batch["text"])
            options: dict[str, Any] = dict(
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
                batch_size=min(4, kwargs.get("batch_size") or 4),
            )
            raw1 = self.first.encode(
                texts, prompt="query: " if is_q else "passage: ", **options
            ).astype(np.float32)
            raw2 = self.second.encode(
                texts, prompt=f"Instruct: {inst}\nQuery:" if is_q else " ", **options
            ).astype(np.float32)
            outputs.append(self._combine(texts, raw1, raw2, is_q))
        return (
            np.concatenate(outputs)
            if outputs
            else np.empty((0, 8192), dtype=np.float32)
        )

    def _combine(
        self, texts: list[str], raw1: np.ndarray, raw2: np.ndarray, is_q: bool
    ) -> np.ndarray:
        import torch

        role = "q" if is_q else "d"
        cfg = self.cfg
        mu1, mu2 = cfg["mu1_" + role], cfg["mu2_" + role]
        u1 = l2_center_norm(raw1, mu1, cfg["beta1"])
        u2 = l2_center_norm(raw2, mu2, cfg["beta2"])
        if is_q:
            features = np.concatenate(
                [
                    extract_surface_features_v62(texts),
                    extract_cone_geometry_features(raw1, raw2, mu1, mu2),
                ],
                axis=1,
            )
            with torch.inference_mode():
                w = self.gate.forward_w1(
                    torch.from_numpy(u1),
                    torch.from_numpy(u2),
                    torch.from_numpy(features),
                    temp=cfg["temp"],
                ).numpy()[:, None]
            g = linear_w1_to_unit_power_g1_np(w)
            a, b = np.sqrt(g), np.sqrt(1 - g)
        else:
            a, b = math.sqrt(cfg["a1"]), math.sqrt(cfg["a2"])
        return np.concatenate([a * u1, b * u2], axis=1).astype(np.float32)


total_recall_dual_16b = ModelMeta(
    loader=TotalRecallDual16B,
    name="minimodels-ai/Total-Recall-Dual-16B",
    revision="03de572c04ae959c185154a5ec03b99e8d6678a6",
    output_dtypes=OutputDType.FLOAT32,
    citation=None,
    contacts=None,
    extra_requirements_groups=[
        "numpy>=2.0",
        "torch>=2.6",
        "sentence-transformers>=6.0",
    ],
    release_date="2026-12-20",
    languages=[
        "eng-Latn",
        "deu-Latn",
        "fra-Latn",
        "jpn-Jpan",
        "zho-Hans",
        "spa-Latn",
        "ara-Arab",
        "rus-Cyrl",
    ],
    n_parameters=7_952_683_008 + 7_567_295_488,
    n_embedding_parameters=536_870_912 + 621_219_840,
    memory_usage_mb=15169 + 14433,
    max_tokens=18480,
    embed_dim=8192,
    license="openmdw-1.1",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "Transformers"],
    reference="https://huggingface.co/minimodels-ai/Total-Recall-Dual-16B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=None,
    adapted_from="nvidia/Nemotron-3-Embed-8B-BF16",
    superseded_by=None,
    modalities=["text"],
    model_type=["dense"],
)
