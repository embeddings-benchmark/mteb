from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta

from .rerankers_custom import RerankerWrapper

if TYPE_CHECKING:
    from torch.utils.data import DataLoader
    from transformers import PreTrainedTokenizerBase

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType


logger = logging.getLogger(__name__)


# Based on https://github.com/castorini/pygaggle/blob/f54ae53d6183c1b66444fa5a0542301e0d1090f5/pygaggle/rerank/base.py#L63
prediction_tokens = {
    "castorini/monot5-small-msmarco-10k": ["▁false", "▁true"],
    "castorini/monot5-small-msmarco-100k": ["▁false", "▁true"],
    "castorini/monot5-base-msmarco": ["▁false", "▁true"],
    "castorini/monot5-base-msmarco-10k": ["▁false", "▁true"],
    "castorini/monot5-large-msmarco": ["▁false", "▁true"],
    "castorini/monot5-large-msmarco-10k": ["▁false", "▁true"],
    "castorini/monot5-base-med-msmarco": ["▁false", "▁true"],
    "castorini/monot5-3b-med-msmarco": ["▁false", "▁true"],
    "castorini/monot5-3b-msmarco-10k": ["▁false", "▁true"],
    "castorini/monot5-3b-msmarco": ["▁false", "▁true"],
    "unicamp-dl/mt5-base-en-msmarco": ["▁no", "▁yes"],
    "unicamp-dl/mt5-base-mmarco-v2": ["▁no", "▁yes"],
    "unicamp-dl/mt5-base-mmarco-v1": ["▁no", "▁yes"],
}


class MonoT5Reranker(RerankerWrapper):
    name: str = "MonoT5"
    prompt_template: str = "Query: {query} Document: {text} Relevant:"

    def __init__(
        self,
        model_name_or_path: str = "castorini/monot5-base-msmarco-10k",
        **kwargs: Any,
    ):
        import torch

        super().__init__(model_name_or_path, **kwargs)
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        from mteb.models._fp32_scoring_head import TokenLogitUpcast
        from mteb.models.sentence_transformer_wrapper import _is_low_precision

        if not self.device:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_args = {}
        if self.fp_options:
            model_args["torch_dtype"] = self.fp_options
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name_or_path, **model_args
        )
        logger.info(f"Using model {model_name_or_path}")

        if kwargs.get("torch_compile"):
            self.torch_compile = kwargs["torch_compile"]
            self.model = torch.compile(self.model)
        else:
            self.torch_compile = False

        self.model.to(self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.token_false_id, self.token_true_id = self.get_prediction_tokens(
            model_name_or_path,
            self.tokenizer,
            kwargs.get("token_false"),
            kwargs.get("token_true"),
        )
        logger.info(f"Using max_length of {self.tokenizer.model_max_length}")
        logger.info(f"Using token_false_id of {self.token_false_id}")
        logger.info(f"Using token_true_id of {self.token_true_id}")
        # fp16/bf16 logits are rounded before the softmax, so nearby scores tie
        lm_head = self.model.get_output_embeddings()
        if _is_low_precision(lm_head.weight):
            lm_head.register_forward_hook(
                TokenLogitUpcast([self.token_false_id, self.token_true_id])
            )
        self.max_length = min(
            2048, self.tokenizer.model_max_length
        )  # sometimes it's a v large number/max int
        logger.info(f"Using max_length of {self.max_length}")

        self.model.eval()

    def get_prediction_tokens(  # noqa: PLR6301
        self,
        model_name_or_path: str,
        tokenizer: PreTrainedTokenizerBase,
        token_false: str | None = None,
        token_true: str | None = None,
    ) -> tuple[int, int]:
        if not (token_false and token_true):
            if model_name_or_path in prediction_tokens:
                token_false, token_true = prediction_tokens[model_name_or_path]
                token_false_id = tokenizer.get_vocab()[token_false]
                token_true_id = tokenizer.get_vocab()[token_true]
                return token_false_id, token_true_id
            raise Exception(
                f"We don't know the indexes for the non-relevant/relevant tokens for\
                        the checkpoint {model_name_or_path} and you did not provide any."
            )
        token_false_id = tokenizer.get_vocab()[token_false]
        token_true_id = tokenizer.get_vocab()[token_true]
        return token_false_id, token_true_id

    def predict(
        self,
        inputs1: DataLoader[BatchedInput],
        inputs2: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        import torch

        scores: list[float] = []
        # score one dataloader batch at a time, so only one batch is held in memory
        with torch.inference_mode():
            for batch1, batch2 in zip(inputs1, inputs2, strict=True):
                queries = batch1["query"]
                instructions = None
                if "instruction" in inputs1.dataset.features:
                    instructions = batch1["instruction"]
                passages = batch2["text"]

                if instructions is not None and instructions[0] is not None:
                    queries = [
                        f"{q} {i}".strip()
                        for i, q in zip(instructions, queries, strict=True)
                    ]

                prompts = [
                    self.prompt_template.format(query=query, text=text)
                    for (query, text) in zip(queries, passages, strict=True)
                ]

                tokens = self.tokenizer(
                    prompts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=self.max_length,
                    pad_to_multiple_of=(8 if self.torch_compile else None),
                ).to(self.device)
                output = self.model.generate(
                    **tokens,
                    max_new_tokens=1,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
                batch_scores = output.scores[0]
                batch_scores = batch_scores[
                    :, [self.token_false_id, self.token_true_id]
                ]
                # upcast the logits to float32 before the softmax
                batch_scores = torch.nn.functional.log_softmax(
                    batch_scores.float(), dim=1
                )
                scores.extend(batch_scores[:, 1].exp().tolist())
        return scores


class LlamaReranker(RerankerWrapper):
    name: str = "LLAMA-Based"

    def __init__(
        self, model_name_or_path: str, is_classification: bool = False, **kwargs: Any
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs.pop("torch_compile", None)
        super().__init__(model_name_or_path, **kwargs)

        if "chat" in model_name_or_path:
            self.template = """<s>[INST] <<SYS>>
You are an expert at finding information. Determine if the following document is relevant to the query (true/false).
<</SYS>>Query: {query}
Document: {text}
Relevant: [/INST]"""
        else:
            self.template = """Determine if the following document is relevant to the query (true/false).

Query: {query}
Document: {text}
Relevant: """

        self.query_instruct_template = "{query} {instruction}"
        logger.info(f"Using query_instruct_template of {self.query_instruct_template}")
        self.is_classification = is_classification

        model_args = {}
        if self.fp_options:
            model_args["torch_dtype"] = self.fp_options

        logger.info(self.template)
        logger.info(model_name_or_path)
        if not self.device:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, **model_args
        )
        self.model.to(self.device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path, padding_side="left"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.token_false_id = self.tokenizer.get_vocab()["false"]
        self.token_true_id = self.tokenizer.get_vocab()["true"]
        self.max_length = min(2048, self.tokenizer.model_max_length)
        logger.info(f"Using max_length of {self.max_length}")
        self.gpu_count = torch.cuda.device_count()
        if self.gpu_count > 1:
            logger.info(f"Using {self.gpu_count} GPUs")
            self.model = torch.nn.DataParallel(self.model)
        self.model.eval()

    def predict(
        self,
        inputs1: DataLoader[BatchedInput],
        inputs2: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        import torch

        scores: list[float] = []
        # score one dataloader batch at a time, so only one batch is held in memory
        with torch.inference_mode():
            for batch1, batch2 in zip(inputs1, inputs2, strict=True):
                queries = batch1["query"]
                instructions = None
                if "instruction" in inputs1.dataset.features:
                    instructions = batch1["instruction"]
                passages = batch2["text"]

                if instructions is not None and instructions[0] is not None:
                    # logger.info(f"Adding instructions to LLAMA queries")
                    queries = [
                        self.query_instruct_template.format(
                            instruction=i, query=q
                        ).strip()
                        for i, q in zip(instructions, queries, strict=True)
                    ]

                prompts = [
                    self.template.format(query=query, text=text)
                    for (query, text) in zip(queries, passages, strict=True)
                ]
                if "{query}" in prompts[0]:
                    raise ValueError("Query not replaced")
                if "{text}" in prompts[0]:
                    raise ValueError("Text not replaced")
                if "{instruction}" in prompts[0]:
                    raise ValueError("Instruction not replaced")

                tokens = self.tokenizer(
                    prompts,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                    max_length=self.max_length,
                    pad_to_multiple_of=None,
                ).to(self.device)
                if "token_type_ids" in tokens:
                    del tokens["token_type_ids"]
                if not self.is_classification:
                    batch_scores = self.model(**tokens).logits[:, -1, :]
                    true_vector = batch_scores[:, self.token_true_id]
                    false_vector = batch_scores[:, self.token_false_id]
                    batch_scores = torch.stack([false_vector, true_vector], dim=1)
                    # upcast the logits to float32 before the softmax
                    batch_scores = torch.nn.functional.log_softmax(
                        batch_scores.float(), dim=1
                    )
                    scores.extend(batch_scores[:, 1].exp().tolist())
                else:
                    batch_scores = self.model(**tokens).logits
                    # upcast the logits to float32 before the softmax
                    batch_scores = torch.nn.functional.log_softmax(
                        batch_scores.float(), dim=1
                    )
                    scores.extend(batch_scores[:, 1].exp().tolist())

        return scores


class MistralReranker(LlamaReranker):
    name: str = "Mistral"

    def __init__(self, model_name_or_path: str, **kwargs: Any):
        # use the base class for everything except template
        super().__init__(model_name_or_path, **kwargs)
        self.template = """<s>[INST] You are an expert Google searcher, whose job is to determine if the following document is relevant to the query (true/false).
Query: {query}
Document: {text}
Relevant (either "true" or "false"): [/INST]"""
        self.max_length = min(2048, self.tokenizer.model_max_length)
        logger.info(f"Using max_length of {self.max_length}")
        logger.info(f"Using template of {self.template}")


class FollowIRReranker(LlamaReranker):
    name: str = "FollowIR"

    def __init__(self, model_name_or_path: str, **kwargs: Any):
        # use the base class for everything except template
        super().__init__(model_name_or_path, **kwargs)
        self.template = """<s> [INST] You are an expert Google searcher, whose job is to determine if the following document is relevant to the query (true/false). Answer using only one word, one of those two choices.

Query: {query}
Document: {text}
Relevant (only output one word, either "true" or "false"): [/INST] """
        self.max_length = min(2048, self.tokenizer.model_max_length)
        logger.info(f"Using template of {self.template}")


class FLANT5Reranker(MonoT5Reranker):
    name: str = "FLAN-T5"
    prompt_template: str = """Is the following passage relevant to the query?
Query: {query}
Passage: {text}"""

    def get_prediction_tokens(self, *args: Any, **kwargs: Any) -> tuple[int, int]:
        yes_token_id, *_ = self.tokenizer.encode("yes")
        no_token_id, *_ = self.tokenizer.encode("no")
        return no_token_id, yes_token_id


monot5_small = ModelMeta(
    loader=MonoT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="castorini/monot5-small-msmarco-10k",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="77f8e3f7b1eb1afe353aa21a7c3a2fc8feca702e",
    release_date="2022-03-28",
    n_parameters=None,
    n_embedding_parameters=16_449_536,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license=None,
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=None,
    framework=["PyTorch", "Transformers"],
    citation="""@misc{rosa_no_2022,
      title={No Parameter Left Behind: How Distillation and Model Size Affect Zero-Shot Retrieval},
      author={Guilherme Moraes Rosa and Luiz Bonifacio and Vitor Jeronymo and Hugo Abonizio and Marzieh Fadaee and Roberto Lotufo and Rodrigo Nogueira},
      year={2022},
      eprint={2206.02873},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2206.02873},
    }""",
)

monot5_base = ModelMeta(
    loader=MonoT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="castorini/monot5-base-msmarco-10k",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="f15657ab3d2a5dd0b9a30c8c0b6a0a73c9cb5884",
    release_date="2022-03-28",
    citation="""@misc{rosa_no_2022,
      title={No Parameter Left Behind: How Distillation and Model Size Affect Zero-Shot Retrieval},
      author={Guilherme Moraes Rosa and Luiz Bonifacio and Vitor Jeronymo and Hugo Abonizio and Marzieh Fadaee and Roberto Lotufo and Rodrigo Nogueira},
      year={2022},
      eprint={2206.02873},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2206.02873},
    }""",
    n_parameters=296926464,
    n_embedding_parameters=24_674_304,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license=None,
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=None,
    framework=["PyTorch", "Transformers"],
)

monot5_large = ModelMeta(
    loader=MonoT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="castorini/monot5-large-msmarco-10k",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="48cfad1d8dd587670393f27ee8ec41fde63e3d98",
    release_date="2022-03-28",
    n_parameters=None,
    n_embedding_parameters=32_899_072,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license=None,
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=None,
    framework=["PyTorch", "Transformers"],
    citation="""@misc{rosa_no_2022,
      title={No Parameter Left Behind: How Distillation and Model Size Affect Zero-Shot Retrieval},
      author={Guilherme Moraes Rosa and Luiz Bonifacio and Vitor Jeronymo and Hugo Abonizio and Marzieh Fadaee and Roberto Lotufo and Rodrigo Nogueira},
      year={2022},
      eprint={2206.02873},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2206.02873},
    }""",
)

monot5_3b = ModelMeta(
    loader=MonoT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="castorini/monot5-3b-msmarco-10k",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="bc0c419a438c81f592f878ce32430a1823f5db6c",
    release_date="2022-03-28",
    n_parameters=2950295552,
    n_embedding_parameters=32_899_072,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license=None,
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=None,
    framework=["PyTorch", "Transformers"],
    reference="https://huggingface.co/castorini/monot5-3b-msmarco-10k",
    citation="""@misc{rosa_no_2022,
      title={No Parameter Left Behind: How Distillation and Model Size Affect Zero-Shot Retrieval},
      author={Guilherme Moraes Rosa and Luiz Bonifacio and Vitor Jeronymo and Hugo Abonizio and Marzieh Fadaee and Roberto Lotufo and Rodrigo Nogueira},
      year={2022},
      eprint={2206.02873},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2206.02873},
    }""",
)

flant5_base = ModelMeta(
    loader=FLANT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="google/flan-t5-base",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="7bcac572ce56db69c1ea7c8af255c5d7c9672fc2",
    release_date="2022-10-21",
    citation="""@article{chung_scaling_2024,
  archiveprefix = {arXiv},
  author = {Hyung Won Chung and Le Hou and Shayne Longpre and Barret Zoph and Yi Tay and William Fedus and Yunxuan Li and Xuezhi Wang and Mostafa Dehghani and Siddhartha Brahma and Albert Webson and Shixiang Shane Gu and Zhuyun Dai and Mirac Suzgun and Xinyun Chen and Aakanksha Chowdhery and Alex Castro-Ros and Marie Pellat and Kevin Robinson and Dasha Valter and Sharan Narang and Gaurav Mishra and Adams Yu and Vincent Y. Zhao and Yanping Huang and Andrew M. Dai and Hongkun Yu and Slav Petrov and Ed H. Chi and Jeff Dean and Jacob Devlin and Adam Roberts and Denny Zhou and Quoc V. Le and Jason Wei},
  eprint = {2210.11416},
  journal = {J. Mach. Learn. Res.},
  pages = {70:1-70:53},
  title = {Scaling Instruction-Finetuned Language Models},
  url = {https://jmlr.org/papers/v25/23-0870.html},
  volume = {25},
  year = {2024},
}
    """,
    training_datasets=set(
        # "svakulenk0/qrecc": ["train"],
        # "taskmaster2": ["train"],
        # "djaym7/wiki_dialog": ["train"],
        # "deepmind/code_contests": ["train"],
        # "lambada": ["train"],
        # "gsm8k": ["train"],
        # "aqua_rat": ["train"],
        # "esnli": ["train"],
        # "quasc": ["train"],
        # "qed": ["train"],
    ),
    n_parameters=247577856,
    n_embedding_parameters=24_674_304,
    memory_usage_mb=944,
    max_tokens=None,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/google/flan-t5-base",
)

flant5_large = ModelMeta(
    loader=FLANT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="google/flan-t5-large",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a",
    release_date="2022-10-21",
    citation="""@article{chung_scaling_2024,
  archiveprefix = {arXiv},
  author = {Hyung Won Chung and Le Hou and Shayne Longpre and Barret Zoph and Yi Tay and William Fedus and Yunxuan Li and Xuezhi Wang and Mostafa Dehghani and Siddhartha Brahma and Albert Webson and Shixiang Shane Gu and Zhuyun Dai and Mirac Suzgun and Xinyun Chen and Aakanksha Chowdhery and Alex Castro-Ros and Marie Pellat and Kevin Robinson and Dasha Valter and Sharan Narang and Gaurav Mishra and Adams Yu and Vincent Y. Zhao and Yanping Huang and Andrew M. Dai and Hongkun Yu and Slav Petrov and Ed H. Chi and Jeff Dean and Jacob Devlin and Adam Roberts and Denny Zhou and Quoc V. Le and Jason Wei},
  eprint = {2210.11416},
  journal = {J. Mach. Learn. Res.},
  pages = {70:1-70:53},
  title = {Scaling Instruction-Finetuned Language Models},
  url = {https://jmlr.org/papers/v25/23-0870.html},
  volume = {25},
  year = {2024},
}
    """,
    training_datasets=set(
        # "svakulenk0/qrecc": ["train"],
        # "taskmaster2": ["train"],
        # "djaym7/wiki_dialog": ["train"],
        # "deepmind/code_contests": ["train"],
        # "lambada": ["train"],
        # "gsm8k": ["train"],
        # "aqua_rat": ["train"],
        # "esnli": ["train"],
        # "quasc": ["train"],
        # "qed": ["train"],
    ),
    n_parameters=783150080,
    n_embedding_parameters=32_899_072,
    memory_usage_mb=2987,
    max_tokens=None,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/google/flan-t5-large",
)

flant5_xl = ModelMeta(
    loader=FLANT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="google/flan-t5-xl",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="7d6315df2c2fb742f0f5b556879d730926ca9001",
    release_date="2022-10-21",
    citation="""@article{chung_scaling_2024,
  archiveprefix = {arXiv},
  author = {Hyung Won Chung and Le Hou and Shayne Longpre and Barret Zoph and Yi Tay and William Fedus and Yunxuan Li and Xuezhi Wang and Mostafa Dehghani and Siddhartha Brahma and Albert Webson and Shixiang Shane Gu and Zhuyun Dai and Mirac Suzgun and Xinyun Chen and Aakanksha Chowdhery and Alex Castro-Ros and Marie Pellat and Kevin Robinson and Dasha Valter and Sharan Narang and Gaurav Mishra and Adams Yu and Vincent Y. Zhao and Yanping Huang and Andrew M. Dai and Hongkun Yu and Slav Petrov and Ed H. Chi and Jeff Dean and Jacob Devlin and Adam Roberts and Denny Zhou and Quoc V. Le and Jason Wei},
  eprint = {2210.11416},
  journal = {J. Mach. Learn. Res.},
  pages = {70:1-70:53},
  title = {Scaling Instruction-Finetuned Language Models},
  url = {https://jmlr.org/papers/v25/23-0870.html},
  volume = {25},
  year = {2024},
}
    """,
    training_datasets=set(
        # "svakulenk0/qrecc": ["train"],
        # "taskmaster2": ["train"],
        # "djaym7/wiki_dialog": ["train"],
        # "deepmind/code_contests": ["train"],
        # "lambada": ["train"],
        # "gsm8k": ["train"],
        # "aqua_rat": ["train"],
        # "esnli": ["train"],
        # "quasc": ["train"],
        # "qed": ["train"],
    ),
    n_parameters=None,
    n_embedding_parameters=65_798_144,
    memory_usage_mb=10871,
    max_tokens=None,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    framework=["PyTorch", "Transformers", "safetensors"],
)

flant5_xxl = ModelMeta(
    loader=FLANT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="google/flan-t5-xxl",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="ae7c9136adc7555eeccc78cdd960dfd60fb346ce",
    release_date="2022-10-21",
    citation="""@article{chung_scaling_2024,
  archiveprefix = {arXiv},
  author = {Hyung Won Chung and Le Hou and Shayne Longpre and Barret Zoph and Yi Tay and William Fedus and Yunxuan Li and Xuezhi Wang and Mostafa Dehghani and Siddhartha Brahma and Albert Webson and Shixiang Shane Gu and Zhuyun Dai and Mirac Suzgun and Xinyun Chen and Aakanksha Chowdhery and Alex Castro-Ros and Marie Pellat and Kevin Robinson and Dasha Valter and Sharan Narang and Gaurav Mishra and Adams Yu and Vincent Y. Zhao and Yanping Huang and Andrew M. Dai and Hongkun Yu and Slav Petrov and Ed H. Chi and Jeff Dean and Jacob Devlin and Adam Roberts and Denny Zhou and Quoc V. Le and Jason Wei},
  eprint = {2210.11416},
  journal = {J. Mach. Learn. Res.},
  pages = {70:1-70:53},
  title = {Scaling Instruction-Finetuned Language Models},
  url = {https://jmlr.org/papers/v25/23-0870.html},
  volume = {25},
  year = {2024},
}
    """,
    training_datasets=set(
        # "svakulenk0/qrecc": ["train"],
        # "taskmaster2": ["train"],
        # "djaym7/wiki_dialog": ["train"],
        # "deepmind/code_contests": ["train"],
        # "lambada": ["train"],
        # "gsm8k": ["train"],
        # "aqua_rat": ["train"],
        # "esnli": ["train"],
        # "quasc": ["train"],
        # "qed": ["train"],
    ),
    n_parameters=None,
    n_embedding_parameters=131_596_288,
    memory_usage_mb=42980,
    max_tokens=None,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    framework=["PyTorch", "Transformers", "safetensors"],
)


llama2_7b = ModelMeta(
    loader=LlamaReranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="meta-llama/Llama-2-7b-hf",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="01c7f73d771dfac7d292323805ebc428287df4f9",
    release_date="2023-07-18",
    n_parameters=None,
    n_embedding_parameters=131_072_000,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license="https://huggingface.co/meta-llama/Llama-2-7b-hf/blob/01c7f73d771dfac7d292323805ebc428287df4f9/LICENSE.txt",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    citation="""@misc{touvron_llama_2023,
      title={Llama 2: Open Foundation and Fine-Tuned Chat Models},
      author={Hugo Touvron and Louis Martin and Kevin Stone and Peter Albert and Amjad Almahairi and Yasmine Babaei and Nikolay Bashlykov and Soumya Batra and Prajjwal Bhargava and Shruti Bhosale and Dan Bikel and Lukas Blecher and Cristian Canton Ferrer and Moya Chen and Guillem Cucurull and David Esiobu and Jude Fernandes and Jeremy Fu and Wenyin Fu and Brian Fuller and Cynthia Gao and Vedanuj Goswami and Naman Goyal and Anthony Hartshorn and Saghar Hosseini and Rui Hou and Hakan Inan and Marcin Kardas and Viktor Kerkez and Madian Khabsa and Isabel Kloumann and Artem Korenev and Punit Singh Koura and Marie-Anne Lachaux and Thibaut Lavril and Jenya Lee and Diana Liskovich and Yinghai Lu and Yuning Mao and Xavier Martinet and Todor Mihaylov and Pushkar Mishra and Igor Molybog and Yixin Nie and Andrew Poulton and Jeremy Reizenstein and Rashi Rungta and Kalyan Saladi and Alan Schelten and Ruan Silva and Eric Michael Smith and Ranjan Subramanian and Xiaoqing Ellen Tan and Binh Tang and Ross Taylor and Adina Williams and Jian Xiang Kuan and Puxin Xu and Zheng Yan and Iliyan Zarov and Yuchen Zhang and Angela Fan and Melanie Kambadur and Sharan Narang and Aurelien Rodriguez and Robert Stojnic and Sergey Edunov and Thomas Scialom},
      year={2023},
      eprint={2307.09288},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2307.09288},
    }""",
)

llama2_7b_chat = ModelMeta(
    loader=LlamaReranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="meta-llama/Llama-2-7b-chat-hf",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="f5db02db724555f92da89c216ac04704f23d4590",
    release_date="2023-07-18",
    citation="""@misc{touvron_llama_2023,
      title={Llama 2: Open Foundation and Fine-Tuned Chat Models},
      author={Hugo Touvron and Louis Martin and Kevin Stone and Peter Albert and Amjad Almahairi and Yasmine Babaei and Nikolay Bashlykov and Soumya Batra and Prajjwal Bhargava and Shruti Bhosale and Dan Bikel and Lukas Blecher and Cristian Canton Ferrer and Moya Chen and Guillem Cucurull and David Esiobu and Jude Fernandes and Jeremy Fu and Wenyin Fu and Brian Fuller and Cynthia Gao and Vedanuj Goswami and Naman Goyal and Anthony Hartshorn and Saghar Hosseini and Rui Hou and Hakan Inan and Marcin Kardas and Viktor Kerkez and Madian Khabsa and Isabel Kloumann and Artem Korenev and Punit Singh Koura and Marie-Anne Lachaux and Thibaut Lavril and Jenya Lee and Diana Liskovich and Yinghai Lu and Yuning Mao and Xavier Martinet and Todor Mihaylov and Pushkar Mishra and Igor Molybog and Yixin Nie and Andrew Poulton and Jeremy Reizenstein and Rashi Rungta and Kalyan Saladi and Alan Schelten and Ruan Silva and Eric Michael Smith and Ranjan Subramanian and Xiaoqing Ellen Tan and Binh Tang and Ross Taylor and Adina Williams and Jian Xiang Kuan and Puxin Xu and Zheng Yan and Iliyan Zarov and Yuchen Zhang and Angela Fan and Melanie Kambadur and Sharan Narang and Aurelien Rodriguez and Robert Stojnic and Sergey Edunov and Thomas Scialom},
      year={2023},
      eprint={2307.09288},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2307.09288},
    }""",
    n_parameters=7_000_000_000,
    n_embedding_parameters=131_072_000,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license="https://huggingface.co/meta-llama/Llama-2-7b-hf/blob/01c7f73d771dfac7d292323805ebc428287df4f9/LICENSE.txt",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/meta-llama/Llama-2-7b-chat-hf",
)

mistral_7b = ModelMeta(
    loader=MistralReranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="mistralai/Mistral-7B-Instruct-v0.2",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="3ad372fc79158a2148299e3318516c786aeded6c",
    release_date="2023-12-11",
    n_parameters=7241732096,
    n_embedding_parameters=131072000,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2",
    citation="""@misc{jiang_mistral_2023,
      title={Mistral 7B},
      author={Albert Q. Jiang and Alexandre Sablayrolles and Arthur Mensch and Chris Bamford and Devendra Singh Chaplot and Diego de las Casas and Florian Bressand and Gianna Lengyel and Guillaume Lample and Lucile Saulnier and Lélio Renard Lavaud and Marie-Anne Lachaux and Pierre Stock and Teven Le Scao and Thibaut Lavril and Thomas Wang and Timothée Lacroix and William El Sayed},
      year={2023},
      eprint={2310.06825},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2310.06825},
    }""",
)

followir_7b = ModelMeta(
    loader=FollowIRReranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="jhu-clsp/FollowIR-7B",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="4d25d437e38b510c01852070c0731e8f6e1875d1",
    release_date="2024-04-29",
    training_datasets=set(
        # "jhu-clsp/FollowIR-train"
    ),
    n_parameters=7110660096,
    n_embedding_parameters=131072000,
    memory_usage_mb=13813,
    max_tokens=None,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/jhu-clsp/FollowIR-7B",
    citation="""
    @inproceedings{weller_followir_2025,
  address = {Albuquerque, New Mexico},
  author = {Weller, Orion and Chang, Benjamin and MacAvaney, Sean and Lo, Kyle and Cohan, Arman and Van Durme, Benjamin and Lawrie, Dawn and Soldaini, Luca},
  booktitle = {Proceedings of the 2025 Conference of the Nations of the {A}mericas Chapter of the {A}ssociation for {C}omputational {L}inguistics: Human Language Technologies (Volume 1: Long Papers)},
  doi = {10.18653/v1/2025.naacl-long.597},
  editor = {Chiruzzo, Luis and Ritter, Alan and Wang, Lu},
  isbn = {979-8-89176-189-6},
  month = {apr},
  pages = {11926--11942},
  publisher = {Association for Computational Linguistics},
  title = {{F}ollow{IR}: Evaluating and Teaching Information Retrieval Models to Follow Instructions},
  url = {https://aclanthology.org/2025.naacl-long.597/},
  year = {2025},
}
    """,
)


mt5_languages = [
    "afr-Latn",
    "sqi-Latn",
    "amh-Ethi",
    "ara-Arab",
    "hye-Armn",
    "aze-Latn",
    "eus-Latn",
    "bel-Cyrl",
    "ben-Beng",
    "bul-Cyrl",
    "mya-Mymr",
    "cat-Latn",
    "ceb-Latn",
    "nya-Latn",
    "zho-Hans",
    "cos-Latn",
    "ces-Latn",
    "dan-Latn",
    "nld-Latn",
    "eng-Latn",
    "epo-Latn",
    "est-Latn",
    "fil-Latn",
    "fin-Latn",
    "fra-Latn",
    "glg-Latn",
    "kat-Geor",
    "deu-Latn",
    "ell-Grek",
    "guj-Gujr",
    "hat-Latn",
    "hau-Latn",
    "haw-Latn",
    "heb-Hebr",
    "hin-Deva",
    "hmn-Latn",
    "hun-Latn",
    "isl-Latn",
    "ibo-Latn",
    "ind-Latn",
    "gle-Latn",
    "ita-Latn",
    "jpn-Jpan",
    "jav-Latn",
    "kan-Knda",
    "kaz-Cyrl",
    "khm-Khmr",
    "kor-Hang",
    "kur-Latn",
    "kir-Cyrl",
    "lao-Laoo",
    "lat-Latn",
    "lav-Latn",
    "lit-Latn",
    "ltz-Latn",
    "mkd-Cyrl",
    "mlg-Latn",
    "msa-Latn",
    "mal-Mlym",
    "mlt-Latn",
    "mri-Latn",
    "mar-Deva",
    "mon-Cyrl",
    "nep-Deva",
    "nor-Latn",
    "nno-Latn",
    "nob-Latn",
    "pus-Arab",
    "fas-Arab",
    "pol-Latn",
    "por-Latn",
    "pan-Guru",
    "ron-Latn",
    "rus-Cyrl",
    "smo-Latn",
    "gla-Latn",
    "srp-Cyrl",
    "sna-Latn",
    "snd-Arab",
    "sin-Sinh",
    "slk-Latn",
    "slv-Latn",
    "som-Latn",
    "sot-Latn",
    "spa-Latn",
    "sun-Latn",
    "swa-Latn",
    "swe-Latn",
    "tgk-Cyrl",
    "tam-Taml",
    "tel-Telu",
    "tha-Thai",
    "tur-Latn",
    "ukr-Cyrl",
    "urd-Arab",
    "uzb-Latn",
    "vie-Latn",
    "cym-Latn",
    "fry-Latn",
    "xho-Latn",
    "yid-Hebr",
    "yor-Latn",
    "zul-Latn",
]

mt5_base_mmarco_v2 = ModelMeta(
    loader=MonoT5Reranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="unicamp-dl/mt5-base-mmarco-v2",
    model_type=["cross-encoder"],
    languages=mt5_languages,
    open_weights=True,
    revision="cc0a949b9f21efcaba45c8cabb998ad02ce8d4e7",
    release_date="2022-01-05",
    citation="""@article{bonifacio_mmarco_2021,
  author = {Luiz Bonifacio and
Israel Campiotti and
Roberto de Alencar Lotufo and
Rodrigo Frassetto Nogueira},
  bibsource = {dblp computer science bibliography, https://dblp.org},
  biburl = {https://dblp.org/rec/journals/corr/abs-2108-13897.bib},
  eprint = {2108.13897},
  eprinttype = {arXiv},
  journal = {CoRR},
  timestamp = {Mon, 20 Mar 2023 15:35:34 +0100},
  title = {mMARCO: {A} Multilingual Version of {MS} {MARCO} Passage Ranking Dataset},
  url = {https://arxiv.org/abs/2108.13897},
  volume = {abs/2108.13897},
  year = {2021},
}
""",
    training_datasets={"MSMARCO"},
    n_parameters=None,
    n_embedding_parameters=192_086_016,
    memory_usage_mb=None,
    max_tokens=None,
    embed_dim=None,
    license="mit",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    framework=["PyTorch", "Transformers"],
)
