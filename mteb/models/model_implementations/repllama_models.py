from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np
from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import (
    ModelMeta,
    ScoringFunction,
)
from mteb.types import OutputDType, PromptType

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch
    from torch.utils.data import DataLoader
    from transformers import BatchEncoding, PreTrainedTokenizerBase

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models.models_protocols import EncoderProtocol
    from mteb.types import Array, BatchedInput

logger = logging.getLogger(__name__)


class RepLLaMAModel(AbsEncoder):
    def __init__(
        self,
        peft_model_name_or_path: str,
        *,
        base_model_name_or_path: str,
        torch_dtype: torch.dtype,
        device_map: str,
        model_prompts: dict[str, str] | None = None,
        **kwargs: Any,
    ):
        from peft import PeftModel
        from transformers import AutoModel, AutoTokenizer

        self.base_model = AutoModel.from_pretrained(
            base_model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        self.model = PeftModel.from_pretrained(self.base_model, peft_model_name_or_path)
        self.model = self.model.merge_and_unload()

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name_or_path)
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        # set the max_length for the evals as they did, although the model can handle longer
        self.model.config.max_length = 512
        self.tokenizer.model_max_length = 512
        self.model_prompts = self.validate_task_to_prompt_name(model_prompts)

    def create_batch_dict(
        self, tokenizer: PreTrainedTokenizerBase, input_texts: list[str]
    ) -> BatchEncoding:
        max_length = self.model.config.max_length
        batch_dict = tokenizer(
            input_texts,
            max_length=max_length - 1,
            return_token_type_ids=False,
            return_attention_mask=False,
            padding=False,
            truncation=True,
        )
        batch_dict["input_ids"] = [
            input_ids + [tokenizer.eos_token_id]
            for input_ids in batch_dict["input_ids"]
        ]
        return tokenizer.pad(
            batch_dict,
            padding=True,
            pad_to_multiple_of=8,
            return_attention_mask=True,
            return_tensors="pt",
        )

    def combine_query_and_instruction(  # noqa: PLR6301
        self, query: str, instruction: str
    ) -> str:
        end_punct = "?" if query.strip()[-1] not in ["?", ".", "!"] else ""  # noqa: PLR6201
        return f"{query}{end_punct} {instruction}".strip()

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
        import torch.nn.functional as F

        batch_size = 16 if "batch_size" not in kwargs else kwargs.pop("batch_size")
        all_embeddings = []
        prompt_name = self.get_prompt_name(task_metadata, prompt_type)
        prompt = self.model_prompts.get(prompt_name)
        sentences = [text for batch in inputs for text in batch["text"]]

        if prompt:
            if prompt_type == "queries":
                sentences = [
                    f"{prompt}{sentence.strip()}".strip() for sentence in sentences
                ]
            else:
                sentences = [f"{prompt}{sentence}".strip() for sentence in sentences]

        for i in tqdm(range(0, len(sentences), batch_size)):
            batch_texts = sentences[i : i + batch_size]

            batch_dict = self.create_batch_dict(self.tokenizer, batch_texts)
            batch_dict = {
                key: value.to(self.model.device) for key, value in batch_dict.items()
            }

            with torch.cuda.amp.autocast(), torch.no_grad():
                outputs = self.model(**batch_dict)
                last_hidden_state = outputs.last_hidden_state
                sequence_lengths = batch_dict["attention_mask"].sum(dim=1) - 1
                batch_size = last_hidden_state.shape[0]
                reps = last_hidden_state[
                    torch.arange(batch_size, device=last_hidden_state.device),
                    sequence_lengths,
                ]
                embeddings = F.normalize(reps, p=2, dim=-1)
                all_embeddings.append(embeddings.cpu().detach().numpy())

        return np.concatenate(all_embeddings, axis=0)


def _loader(
    wrapper: type[RepLLaMAModel], **kwargs: Any
) -> Callable[..., EncoderProtocol]:
    _kwargs = kwargs

    def loader_inner(**kwargs: Any) -> EncoderProtocol:
        return wrapper(**_kwargs, **kwargs)

    return loader_inner


model_prompts = {
    PromptType.query.value: "query:  ",
    PromptType.document.value: "passage:  ",
}

REPLLAMA_CITATION = """
@inproceedings{ma_fine-tuning_2024,
  author = {Ma, Xueguang and Wang, Liang and Yang, Nan and Wei, Furu and Lin, Jimmy},
  booktitle = {Proceedings of the 47th International ACM SIGIR Conference on Research and Development in Information Retrieval},
  collection = {SIGIR 2024},
  doi = {10.1145/3626772.3657951},
  month = {July},
  pages = {2421–2425},
  publisher = {ACM},
  series = {SIGIR 2024},
  title = {Fine-Tuning LLaMA for Multi-Stage Text Retrieval},
  url = {https://doi.org/10.1145/3626772.3657951},
  year = {2024},
}
"""

repllama_llama2_original = ModelMeta(
    loader=RepLLaMAModel,
    loader_kwargs=dict(
        base_model_name_or_path="meta-llama/Llama-2-7b-hf",
        device_map="auto",
        torch_dtype=OutputDType.BF16,
        model_prompts=model_prompts,
    ),
    name="castorini/repllama-v1-7b-lora-passage",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="01c7f73d771dfac7d292323805ebc428287df4f9-6097554dfe6e7d93e92f55010b678bcca1e233a8",  # base-peft revision
    release_date="2023-10-11",
    adapted_from="meta-llama/Llama-2-7b-hf",
    training_datasets={
        # "Tevatron/msmarco-passage-aug",
        "mMARCO-NL",  # translation not trained on
    },
    n_parameters=7_000_000_000,
    n_embedding_parameters=131_072_000,
    memory_usage_mb=26703,
    max_tokens=4096,
    embed_dim=4096,
    license="https://huggingface.co/meta-llama/Llama-2-7b-hf/blob/01c7f73d771dfac7d292323805ebc428287df4f9/LICENSE.txt",
    reference="https://huggingface.co/castorini/repllama-v1-7b-lora-passage",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Tevatron"],
    use_instructions=True,
    citation=REPLLAMA_CITATION,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["peft>=0.11.0"],
)


repllama_llama2_reproduced = ModelMeta(
    loader=RepLLaMAModel,
    loader_kwargs=dict(
        base_model_name_or_path="meta-llama/Llama-2-7b-hf",
        device_map="auto",
        torch_dtype=OutputDType.BF16,
        model_prompts=model_prompts,
    ),
    name="samaya-ai/RepLLaMA-reproduced",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="01c7f73d771dfac7d292323805ebc428287df4f9-ad5c1d0938a1e02954bcafb4d811ba2f34052e71",  # base-peft revision
    release_date="2024-09-15",
    n_parameters=7_000_000_000,
    n_embedding_parameters=131_072_000,
    memory_usage_mb=26703,
    max_tokens=4096,
    embed_dim=4096,
    license="apache-2.0",
    reference="https://huggingface.co/samaya-ai/RepLLaMA-reproduced",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["PyTorch", "Tevatron", "safetensors"],
    use_instructions=True,
    citation=REPLLAMA_CITATION,
    public_training_code=None,
    public_training_data=None,
    adapted_from="meta-llama/Llama-2-7b-hf",
    training_datasets=None,
    extra_requirements_groups=["peft>=0.11.0"],
)
