from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.types import PromptType

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput


class UdeverBloomWrapper(AbsEncoder):
    """udever-bloom puts special tokens around each text and embeds the last one.

    The checkpoints ship no sentence-transformers config, so a plain load would use mean pooling without these tokens.
    This follows the usage example of the model card: https://huggingface.co/izhx/udever-bloom-560m
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        max_length: int = 300,  # as in the usage example
        **kwargs: Any,
    ) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, padding_side="left"
        )
        self.model = AutoModel.from_pretrained(
            model_name, revision=revision, **kwargs
        ).to(self.device)
        self.model.eval()

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> Array:
        import torch

        # texts without a role are encoded as queries, see footnote 2 of https://arxiv.org/abs/2310.08232
        start, end = (
            ("[BOD]", "[EOD]")
            if prompt_type == PromptType.document
            else ("[BOQ]", "[EOQ]")
        )
        end_id = self.tokenizer.convert_tokens_to_ids(end)

        embeddings = []
        with torch.inference_mode():
            for batch in tqdm(
                inputs, disable=not show_progress_bar, desc="Text Encoding"
            ):
                # the end token is added after truncation, so long texts keep it
                encoded = self.tokenizer(
                    [start + text for text in batch["text"]],
                    truncation=True,
                    max_length=self.max_length - 1,
                )
                for input_ids, mask in zip(
                    encoded["input_ids"], encoded["attention_mask"], strict=True
                ):
                    input_ids.append(end_id)
                    mask.append(1)
                features = self.tokenizer.pad(encoded, return_tensors="pt").to(
                    self.device
                )
                hidden = self.model(**features).last_hidden_state
                embeddings.append(hidden[:, -1].float().cpu())
        return torch.cat(embeddings)
