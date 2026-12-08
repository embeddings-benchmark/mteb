from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput

logger = logging.getLogger(__name__)

CLM_BASE_MODEL = "Qwen/Qwen3-8B"
CLM_BASE_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
CLM_HEAD_FILENAME = "CLM_v0.1-8B.pt"


def _build_head(
    hidden_size: int,
    width: int,
    depth: int,
    projection_dim: int,
    activation: str,
    layernorm: bool,
    residual: bool,
) -> torch.nn.Module:
    """Projection head with the same module names as ``clm.heads.make_head``.

    ``hidden_size -> width -> (depth - 2) x [width -> width] -> projection_dim`` MLP.
    Reference: https://github.com/Contrastive-LM/CLM/blob/458fa3dcace4ea8b065289d03d4df12452ddd7aa/src/clm/heads.py
    """
    from torch import nn

    act_cls = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}[activation]

    class _Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.inp = nn.Linear(hidden_size, width)
            self.hidden = nn.ModuleList(
                nn.Linear(width, width) for _ in range(depth - 2)
            )
            self.norms = nn.ModuleList(
                nn.LayerNorm(width) if layernorm else nn.Identity()
                for _ in range(depth - 2)
            )
            self.out = nn.Linear(width, projection_dim)
            self.act = act_cls()
            self.residual = residual

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.act(self.inp(x))
            for lin, norm in zip(self.hidden, self.norms, strict=True):
                h = self.act(norm(lin(x)))
                x = x + h if self.residual else h
            return self.out(x)

    return _Head()


class CLMWrapper(AbsEncoder):
    """Contrastive Language Model (CLM): frozen Qwen3-8B encoder plus two projection heads.

    Each text is embedded with Qwen3-8B (no special tokens, no prompt, last-token pooling of
    the final hidden state, L2 normalisation), then passed through the state head (queries)
    or the action head (documents) and L2 normalised again. The score of a pair is the
    cosine of the two projections, as in ``clm.Engine``.

    Reference implementation: https://github.com/Contrastive-LM/CLM (``src/clm/heads.py``,
    ``src/clm/embed_utils.py``, ``src/clm/engine.py``).
    """

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        *,
        base_model_name: str = CLM_BASE_MODEL,
        base_revision: str = CLM_BASE_REVISION,
        head_filename: str = CLM_HEAD_FILENAME,
        max_length: int = 2048,
        dtype: str = "bfloat16",
        device: str | None = None,
        **kwargs: Any,
    ) -> None:
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length

        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model_name, revision=base_revision
        )
        self.model = AutoModel.from_pretrained(
            base_model_name,
            revision=base_revision,
            dtype=getattr(torch, dtype),
            **kwargs,
        )
        self.model.to(self.device)
        self.model.eval()

        head_path = hf_hub_download(model_name, head_filename, revision=revision)
        checkpoint = torch.load(head_path, map_location="cpu", weights_only=True)
        cfg = dict(checkpoint["cfg"])
        head_kwargs = dict(
            hidden_size=cfg.get("hidden_size", 4096),
            width=cfg["width"],
            depth=cfg["depth"],
            projection_dim=cfg.get("projection_dim", 512),
            activation=cfg.get("activation", "gelu"),
            layernorm=cfg.get("layernorm", False),
            residual=cfg.get("residual", False),
        )
        # heads stay in fp32, as in the reference server (vLLM returns fp32 embeddings)
        self.state_head = _build_head(**head_kwargs)
        self.action_head = _build_head(**head_kwargs)
        self.state_head.load_state_dict(checkpoint["state_head"])
        self.action_head.load_state_dict(checkpoint["action_head"])
        self.state_head.to(self.device).eval()
        self.action_head.to(self.device).eval()

    def _token_ids(self, texts: list[str], keep: str) -> list[list[int]]:
        """Token ids without special tokens; ``keep`` picks the head or tail of long texts.

        Mirrors ``clm.embed_utils.Recipe``: states keep their tail, actions their head.
        """
        ids = self.tokenizer(
            [text.strip() or " " for text in texts], add_special_tokens=False
        )["input_ids"]
        cap = self.max_length
        return [x[:cap] if keep == "head" else x[-cap:] for x in ids]

    def _embed_batch(
        self, id_lists: list[list[int]], head: torch.nn.Module
    ) -> np.ndarray:
        """Last-token pooled, L2-normalised encoder states projected by ``head``."""
        import torch
        import torch.nn.functional as F

        lengths = [len(x) for x in id_lists]
        pad_id = self.tokenizer.pad_token_id or 0
        input_ids = torch.full((len(id_lists), max(lengths)), pad_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for row, x in enumerate(id_lists):
            input_ids[row, : len(x)] = torch.tensor(x, dtype=torch.long)
            attention_mask[row, : len(x)] = 1
        hidden = self.model(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device),
            use_cache=False,
        ).last_hidden_state
        last = torch.tensor(lengths, device=hidden.device) - 1
        pooled = hidden[torch.arange(len(id_lists), device=hidden.device), last]
        pooled = F.normalize(pooled.float(), p=2, dim=-1)
        return F.normalize(head(pooled), p=2, dim=-1).cpu().numpy()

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
        import torch

        batch_size = kwargs.get("batch_size", 16)
        texts = [text for batch in inputs for text in batch["text"]]
        # documents are actions, everything else (queries, symmetric tasks) is a state
        is_action = prompt_type == PromptType.document
        head = self.action_head if is_action else self.state_head
        ids = self._token_ids(texts, keep="head" if is_action else "tail")

        order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
        out = np.zeros((len(ids), head.out.out_features), dtype=np.float32)
        with torch.inference_mode():
            for start in tqdm(range(0, len(order), batch_size), desc="CLM encode"):
                idx = order[start : start + batch_size]
                out[idx] = self._embed_batch([ids[i] for i in idx], head)
        return out


CLM_CITATION = """@misc{kwok_contrastive_2026,
  author = {Jacky Kwok and Hangoo Kang and Tarun Suresh and Jon Saad-Falcon and Marco Pavone and Christopher Ré and Azalia Mirhoseini},
  note = {Notion Blog},
  title = {Contrastive Language Models: A System One Model for Fast and Generalizable Decision-Making},
  url = {https://contrastive-lm.notion.site},
  year = {2026},
}"""

clm_v0_1_8b = ModelMeta(
    loader=CLMWrapper,
    loader_kwargs=dict(
        base_model_name=CLM_BASE_MODEL,
        base_revision=CLM_BASE_REVISION,
        max_length=2048,
        dtype="bfloat16",
    ),
    name="Contrastive-LM/CLM-v0.1-8B",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="e939398d4556fcd9400c76fa8c5a513202f42b0a",
    release_date="2026-09-21",
    # Qwen3-8B without the unused lm_head (7,568,405,504) + state and action heads (2 x 9,443,840)
    n_parameters=7_587_293_184,
    n_embedding_parameters=622_329_856,
    memory_usage_mb=14508,
    # the reference server runs the encoder with --max-model-len 2048
    max_tokens=2048,
    embed_dim=512,
    license="apache-2.0",
    reference="https://huggingface.co/Contrastive-LM/CLM-v0.1-8B",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Transformers"],
    use_instructions=False,
    public_training_code=None,
    public_training_data="https://huggingface.co/datasets/Contrastive-LM/CLM-v0.1-Pretrain-Nemotron",
    # Pre-trained on ~60M Nemotron(-CC) diverse QA pairs, mid-trained on ~30M Gemini
    # generated hard negatives for those questions, post-trained on ~1M agent trajectories
    # (Agent Data Protocol, Endless-Terminals, LiteCoder-Terminal-SFT). None are MTEB datasets.
    training_datasets=set(),
    adapted_from=CLM_BASE_MODEL,
    citation=CLM_CITATION,
)
