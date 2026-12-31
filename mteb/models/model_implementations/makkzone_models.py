from __future__ import annotations

from typing import Any

from mteb.models.model_implementations.qwen3_reranker import (
    qwen3_reranker_training_data,
)
from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import CrossEncoderWrapper

_BASE = "Qwen/Qwen3-Reranker-4B"
_PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    "the Query and the Instruct provided. Note that the answer can only be "
    '"yes" or "no".<|im_end|>\n<|im_start|>user\n<Instruct>: Retrieve the passage '
    "that best matches the meaning and specific details of the query.\n<Query>: "
)


def load_makkzone(
    model_name: str, revision: str, device: str | None = None, **kwargs: Any
) -> CrossEncoderWrapper:
    """Use Sentence Transformers for pair batching and apply the released residual head."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from sentence_transformers import CrossEncoder

    class MakkzoneCrossEncoder(CrossEncoder):
        def preprocess(
            self, inputs: list[tuple[str, str]], **kwargs: Any
        ) -> dict[str, torch.Tensor]:
            def tokens(text: str) -> list[int]:
                return self.tokenizer.encode(
                    text.replace("<|", "< |"),
                    add_special_tokens=False,
                    truncation=True,
                    max_length=224,
                )

            rows = []
            for query, passage in inputs:
                start = prefix + tokens(query)[:64] + separator
                rows.append(
                    start + tokens(passage)[: 224 - len(start) - len(end)] + end
                )
            return self.tokenizer.pad(
                {"input_ids": rows},
                padding=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
            )

        def forward(
            self, features: dict[str, torch.Tensor], **kwargs: Any
        ) -> dict[str, torch.Tensor]:
            hidden = self.model.base_model(
                **features, use_cache=False
            ).last_hidden_state
            last = hidden[
                torch.arange(len(hidden), device=hidden.device),
                features["attention_mask"].sum(1) - 1,
            ].float()
            scores = (
                last @ margin
                + (torch.nn.functional.normalize(last, dim=1) * 12) @ delta
            )
            return {"scores": scores}

    device = device or (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = MakkzoneCrossEncoder(
        _BASE,
        revision="22e683669bc0f0bd69640a1354a6d0aebcfeede5",
        device=device,
        model_kwargs={
            "dtype": torch.float16
            if str(device).startswith(("cuda", "mps"))
            else torch.float32
        },
        activation_fn=torch.nn.Identity(),
        **kwargs,
    )
    model.tokenizer.padding_side = "right"
    prefix, separator, end = [
        model.tokenizer.encode(t, add_special_tokens=False)
        for t in (
            _PREFIX,
            "\n<Document>: ",
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        )
    ]
    yes, no = model.tokenizer.convert_tokens_to_ids(["yes", "no"])
    weight = model.model.get_output_embeddings().weight.detach()
    margin = weight[yes].float() - weight[no].float()
    path = hf_hub_download(model_name, "head.safetensors", revision=revision)
    delta = load_file(path)["delta"].to(device)
    return CrossEncoderWrapper(model)


makkzone_reranker_4b = ModelMeta(
    loader=load_makkzone,
    name="makkzone/makkzone-reranker-4b",
    revision="8ebcdff68bafa218e9fdb7262f5aabc9a2688abd",
    release_date="2026-12-31",
    languages=["eng-Latn"],
    n_parameters=4021787136,
    n_embedding_parameters=388272640,
    memory_usage_mb=None,
    max_tokens=224,
    embed_dim=2560,
    license=None,
    open_weights=True,
    public_training_code=None,
    public_training_data=False,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/makkzone/makkzone-reranker-4b",
    similarity_fn_name=None,
    use_instructions=False,
    training_datasets=qwen3_reranker_training_data,
    adapted_from=_BASE,
    modalities=["text"],
    model_type=["cross-encoder"],
    extra_requirements_groups=["sentence-transformers>=6.3.0"],
)
