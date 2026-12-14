from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput


class SGPTSpecBWrapper(AbsEncoder):
    """SGPT bi-encoders trained with special brackets ("specb"): queries are wrapped in ``[ ]`` and documents in ``{ }``.

    The brackets are added as token ids after truncation, so they can't merge with neighbouring tokens and are never cut
    off. Embeddings use position-weighted mean pooling over the last hidden state. This mirrors ``CustomEmbedder`` in
    https://github.com/Muennighoff/sgpt/blob/main/biencoder/beir/beir_dense_retriever.py
    """

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        max_seq_length: int = 300,
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = (
            AutoModel.from_pretrained(model, revision=revision, **kwargs)
            .to(self.device)
            .eval()
        )
        # two positions are reserved for the brackets
        self.max_tokens = max_seq_length - 2
        self.pad_token_id = self.tokenizer.eos_token_id
        self.brackets = {
            PromptType.query: self._bracket_ids("[", "]"),
            PromptType.document: self._bracket_ids("{", "}"),
        }

    def _bracket_ids(self, bos: str, eos: str) -> tuple[list[int], list[int]]:
        return (
            self.tokenizer.encode(bos, add_special_tokens=False),
            self.tokenizer.encode(eos, add_special_tokens=False),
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
        import torch
        from tqdm import tqdm

        # Inputs without a role (STS, classification, ...) get the query brackets, as in the authors'
        # `SentenceTransformerSpecb`, whose `encode` defaults to `is_query=True`:
        # https://github.com/Muennighoff/sgpt/blob/main/README.md
        bos, eos = self.brackets[
            PromptType.document
            if prompt_type == PromptType.document
            else PromptType.query
        ]
        embeddings = []
        with torch.no_grad():
            for batch in tqdm(
                inputs, disable=not kwargs.get("show_progress_bar", True)
            ):
                sequences = []
                for text in batch["text"]:
                    tokens = self.tokenizer.convert_tokens_to_ids(
                        self.tokenizer.tokenize(text.replace("\n", " "))
                    )
                    sequences.append(bos + tokens[: self.max_tokens] + eos)

                max_len = max(len(s) for s in sequences)
                input_ids = torch.full(
                    (len(sequences), max_len), self.pad_token_id, dtype=torch.long
                )
                attention_mask = torch.zeros(
                    (len(sequences), max_len), dtype=torch.long
                )
                for i, seq in enumerate(sequences):
                    input_ids[i, : len(seq)] = torch.tensor(seq)
                    attention_mask[i, : len(seq)] = 1

                hidden = self.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attention_mask.to(self.device),
                ).last_hidden_state
                mask = attention_mask.to(self.device).unsqueeze(-1).to(hidden.dtype)
                weights = (
                    torch.arange(1, max_len + 1, device=self.device)
                    .view(1, -1, 1)
                    .to(hidden.dtype)
                )
                pooled = (hidden * mask * weights).sum(dim=1) / (mask * weights).sum(
                    dim=1
                )
                embeddings.append(pooled.float().cpu().numpy())
        return np.concatenate(embeddings, axis=0)


SGPT_CITATION = """@article{muennighoff_sgpt_2022,
  title={SGPT: GPT Sentence Embeddings for Semantic Search},
  author={Muennighoff, Niklas},
  journal={arXiv preprint arXiv:2202.08904},
  year={2022}
}"""

_SGPT_SHARED = dict(
    loader=SGPTSpecBWrapper,
    model_type=["dense"],
    release_date="2022-02-06",
    languages=None,
    memory_usage_mb=None,
    max_tokens=300,
    open_weights=True,
    public_training_code="https://github.com/Muennighoff/sgpt",
    public_training_data=None,
    framework=["PyTorch", "Transformers"],
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets={"MSMARCO"},
    superseded_by=None,
    citation=SGPT_CITATION,
)

sgpt_125m_weightedmean_msmarco_specb_bitfit = ModelMeta(
    name="Muennighoff/SGPT-125M-weightedmean-msmarco-specb-bitfit",
    revision="c135b3471857e3d8db7fd00ee981d7d1948f0770",
    n_parameters=125_200_128,
    n_embedding_parameters=38_598_912,
    embed_dim=768,
    license=None,
    reference="https://huggingface.co/Muennighoff/SGPT-125M-weightedmean-msmarco-specb-bitfit",
    adapted_from="EleutherAI/gpt-neo-125M",
    **_SGPT_SHARED,
)

sgpt_1_3b_weightedmean_msmarco_specb_bitfit = ModelMeta(
    name="Muennighoff/SGPT-1.3B-weightedmean-msmarco-specb-bitfit",
    revision="bac636ea26b5b810eee6be73fe8c8f484ba1c8c4",
    n_parameters=1_315_579_904,
    n_embedding_parameters=102_930_432,
    embed_dim=2048,
    license=None,
    reference="https://huggingface.co/Muennighoff/SGPT-1.3B-weightedmean-msmarco-specb-bitfit",
    adapted_from="EleutherAI/gpt-neo-1.3B",
    **_SGPT_SHARED,
)

sgpt_2_7b_weightedmean_msmarco_specb_bitfit = ModelMeta(
    name="Muennighoff/SGPT-2.7B-weightedmean-msmarco-specb-bitfit",
    revision="44ec091e09d0366b9681dc853f88bfb619fedd19",
    n_parameters=2_651_312_640,
    n_embedding_parameters=128_663_040,
    embed_dim=2560,
    license=None,
    reference="https://huggingface.co/Muennighoff/SGPT-2.7B-weightedmean-msmarco-specb-bitfit",
    adapted_from="EleutherAI/gpt-neo-2.7B",
    **_SGPT_SHARED,
)

sgpt_5_8b_weightedmean_msmarco_specb_bitfit = ModelMeta(
    name="Muennighoff/SGPT-5.8B-weightedmean-msmarco-specb-bitfit",
    revision="7d8e64fce40a95dfb82e2b9ce8c58c5476910454",
    n_parameters=5_844_402_176,
    n_embedding_parameters=206_446_592,
    embed_dim=4096,
    license="mit",
    reference="https://huggingface.co/Muennighoff/SGPT-5.8B-weightedmean-msmarco-specb-bitfit",
    adapted_from="EleutherAI/gpt-j-6B",
    **_SGPT_SHARED,
)
