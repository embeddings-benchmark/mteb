from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from mteb.models.model_meta import ModelMeta
from mteb.models.sentence_transformer_wrapper import CrossEncoderWrapper

from .bge_models import BGE_15_CITATION, bge_m3_training_data

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType


logger = logging.getLogger(__name__)


class RerankerWrapper:
    def __init__(
        self,
        model_name_or_path: str,
        batch_size: int = 4,
        fp_options: bool | None = None,
        silent: bool = False,
        **kwargs: Any,
    ):
        import torch

        self.model_name_or_path = model_name_or_path
        self.batch_size = batch_size
        self.fp_options = fp_options if fp_options is not None else torch.float32
        if self.fp_options == "auto":
            self.fp_options = torch.float32
        elif self.fp_options == "float16":
            self.fp_options = torch.float16
        elif self.fp_options == "float32":
            self.fp_options = torch.float32
        elif self.fp_options == "bfloat16":
            self.fp_options = torch.bfloat16
        logger.info(f"Using fp_options of {self.fp_options}")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.silent = silent
        self.first_print = True  # for debugging


class BGEReranker(RerankerWrapper):
    name: str = "BGE"

    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-reranker-v2-m3",
        torch_compile: bool = False,
        **kwargs: Any,
    ):
        import torch

        super().__init__(model_name_or_path, **kwargs)
        if not self.device:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_args = {}
        if self.fp_options:
            model_args["torch_dtype"] = self.fp_options

        from FlagEmbedding import FlagReranker

        self.model = FlagReranker(model_name_or_path, use_fp16=True)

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

        with torch.inference_mode():
            queries = [text for batch in inputs1 for text in batch["query"]]
            instructions = None
            if "instruction" in inputs1.dataset.features:
                instructions = [
                    text for batch in inputs1 for text in batch["instruction"]
                ]
            passages = [text for batch in inputs2 for text in batch["text"]]

            if instructions is not None and instructions[0] is not None:
                if len(instructions) != len(queries):
                    raise ValueError(
                        f"Expected {len(queries)} instructions, got {len(instructions)}"
                    )
                queries = [
                    f"{q} {i}".strip()
                    for i, q in zip(instructions, queries, strict=True)
                ]

            if len(queries) != len(passages):
                raise ValueError(
                    f"Expected {len(queries)} passages, got {len(passages)}"
                )
            query_passage_tuples = list(zip(queries, passages, strict=True))
            scores = self.model.compute_score(query_passage_tuples, normalize=True)
            if len(scores) != len(queries):
                raise ValueError(f"Expected {len(queries)} scores, got {len(scores)}")
            return scores


class JinaReranker(RerankerWrapper):
    name = "Jina"

    def __init__(
        self,
        model_name_or_path: str = "jinaai/jina-reranker-v2-base-multilingual",
        torch_compile: bool = False,
        **kwargs: Any,
    ):
        import torch
        from sentence_transformers import CrossEncoder

        super().__init__(model_name_or_path, **kwargs)
        if not self.device:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_args = {}
        if self.fp_options:
            model_args["torch_dtype"] = self.fp_options

        self.model = CrossEncoder(
            model_name_or_path,
            automodel_args={"torch_dtype": "auto"},
            trust_remote_code=True,
        )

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

        with torch.inference_mode():
            queries = [text for batch in inputs1 for text in batch["query"]]
            instructions = None
            if "instruction" in inputs1.dataset.features:
                instructions = [
                    text for batch in inputs1 for text in batch["instruction"]
                ]
            passages = [text for batch in inputs2 for text in batch["text"]]

            if instructions is not None and instructions[0] is not None:
                queries = [
                    f"{q} {i}".strip()
                    for i, q in zip(instructions, queries, strict=True)
                ]

            if self.first_print:
                logger.info(f"Using {queries[0]}")
                self.first_print = False

            sentence_pairs = list(zip(queries, passages, strict=True))
            scores = self.model.predict(sentence_pairs, convert_to_tensor=True)
            return scores


# languages unclear: https://huggingface.co/jinaai/jina-reranker-v2-base-multilingual/discussions/28
jina_reranker_multilingual = ModelMeta(
    loader=JinaReranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="jinaai/jina-reranker-v2-base-multilingual",
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="126747772a932960028d9f4dc93bd5d9c4869be4",
    release_date="2024-09-26",
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=531,
    max_tokens=None,
    embed_dim=None,
    license="cc-by-nc-4.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=None,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "ONNX",
        "safetensors",
    ],
    extra_requirements_groups=["einops>=0.8.0", "transformers<5"],
)

bge_reranker_v2_m3 = ModelMeta(
    loader=BGEReranker,
    loader_kwargs=dict(
        fp_options="float16",
    ),
    name="BAAI/bge-reranker-v2-m3",
    model_type=["cross-encoder"],
    languages=[
        "eng-Latn",
        "ara-Arab",
        "ben-Beng",
        "spa-Latn",
        "fas-Arab",
        "fin-Latn",
        "fra-Latn",
        "hin-Deva",
        "ind-Latn",
        "jpn-Jpan",
        "kor-Hang",
        "rus-Cyrl",
        "swa-Latn",
        "tel-Telu",
        "tha-Thai",
        "zho-Hans",
        "deu-Latn",
        "yor-Latn",
        "dan-Latn",
        "heb-Hebr",
        "hun-Latn",
        "ita-Latn",
        "khm-Khmr",
        "msa-Latn",
        "nld-Latn",
        "nob-Latn",
        "pol-Latn",
        "por-Latn",
        "swe-Latn",
        "tur-Latn",
        "vie-Latn",
        "zho-Hant",
    ],
    open_weights=True,
    revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    release_date="2024-06-24",
    n_parameters=None,
    n_embedding_parameters=256_002_048,
    memory_usage_mb=2166,
    max_tokens=None,
    embed_dim=None,
    license="apache-2.0",
    public_training_code=None,
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets=bge_m3_training_data,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    citation="""
@inproceedings{li_llama2vec_2024,
  address = {Bangkok, Thailand},
  author = {Li, Chaofan and Liu, Zheng and Xiao, Shitao and Shao, Yingxia and Lian, Defu},
  booktitle = {Proceedings of the 62nd Annual Meeting of the {A}ssociation for {C}omputational {L}inguistics (Volume 1: Long Papers)},
  doi = {10.18653/v1/2024.acl-long.191},
  editor = {Ku, Lun-Wei and Martins, Andre and Srikumar, Vivek},
  month = {aug},
  pages = {3490--3500},
  publisher = {Association for Computational Linguistics},
  title = {{L}lama2{V}ec: Unsupervised Adaptation of Large Language Models for Dense Retrieval},
  url = {https://aclanthology.org/2024.acl-long.191/},
  year = {2024},
}
    @inproceedings{chen_m3-embedding_2024,
  address = {Bangkok, Thailand},
  author = {Chen, Jianlyu and Xiao, Shitao and Zhang, Peitian and Luo, Kun and Lian, Defu and Liu, Zheng},
  booktitle = {Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2024},
  doi = {10.18653/v1/2024.findings-acl.137},
  editor = {Ku, Lun-Wei and Martins, Andre and Srikumar, Vivek},
  month = {aug},
  pages = {2318--2335},
  publisher = {Association for Computational Linguistics},
  title = {{M}3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation},
  url = {https://aclanthology.org/2024.findings-acl.137/},
  year = {2024},
}
    """,
    # FlagEmbedding needs lz4, which has no Python 3.15 wheels
    extra_requirements_groups=["FlagEmbedding==1.3.4; python_version < '3.15'"],
)

bge_reranker_training_data = {
    # source: https://github.com/FlagOpen/FlagEmbedding/blob/1.1/FlagEmbedding/reranker/README.md
    "T2Reranking",
    "T2Retrieval",
    "MMarcoReranking",
    "MMarcoRetrieval",
    "DuRetrieval",
    # nli-zh (shibing624/nli_zh) combines these five datasets
    "ATEC",
    "BQ",
    "LCQMC",
    "PAWSX",
    "STSB",
    "MSMARCO",
    "MSMARCOHardNegatives",
    "NanoMSMARCORetrieval",
    "NQ",
    "NQHardNegatives",
    "NanoNQRetrieval",
    "HotpotQA",
    "HotpotQAHardNegatives",
    "NanoHotpotQARetrieval",
    "MrTidyRetrieval",
    # not in mteb
    # NLI (SimCSE)
}

_BGE_RERANKER_COMMON = dict(
    loader=CrossEncoderWrapper,
    model_type=["cross-encoder"],
    languages=["eng-Latn", "zho-Hans"],
    open_weights=True,
    max_tokens=512,
    embed_dim=None,
    license="mit",
    public_training_code="https://github.com/FlagOpen/FlagEmbedding",
    public_training_data=None,
    similarity_fn_name=None,
    use_instructions=False,
    training_datasets=bge_reranker_training_data,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "ONNX",
        "safetensors",
    ],
    citation=BGE_15_CITATION,
)

bge_reranker_base = ModelMeta(
    **_BGE_RERANKER_COMMON,
    name="BAAI/bge-reranker-base",
    revision="2cfc18c9415c912f9d8155881c133215df768a70",
    release_date="2023-09-11",  # initial commit of hf model
    n_parameters=278_044_931,
    n_embedding_parameters=192_001_536,
    memory_usage_mb=1061,
    adapted_from="FacebookAI/xlm-roberta-base",
    reference="https://huggingface.co/BAAI/bge-reranker-base",
)

bge_reranker_large = ModelMeta(
    **_BGE_RERANKER_COMMON,
    name="BAAI/bge-reranker-large",
    revision="55611d7bca2a7133960a6d3b71e083071bbfc312",
    release_date="2023-09-12",  # initial commit of hf model
    n_parameters=559_891_971,
    n_embedding_parameters=256_002_048,
    memory_usage_mb=2136,
    adapted_from="FacebookAI/xlm-roberta-large",
    reference="https://huggingface.co/BAAI/bge-reranker-large",
)

# SBERT MS MARCO CrossEncoders (Version 2 models). Same training/data/citation for all.
_MS_MARCO_V2_COMMON = dict(
    loader=CrossEncoderWrapper,
    model_type=["cross-encoder"],
    languages=["eng-Latn"],
    open_weights=True,
    release_date="2021-04-16",
    max_tokens=512,
    license="apache-2.0",
    public_training_code="https://github.com/UKPLab/sentence-transformers/tree/master/examples/cross_encoder/training/ms_marco",
    public_training_data="https://huggingface.co/datasets/sentence-transformers/msmarco",
    similarity_fn_name=None,
    use_instructions=None,
    training_datasets={"MSMARCO"},
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "safetensors",
        "ONNX",
    ],
    citation="""@inproceedings{reimers_sentence-bert_2019,
  address = {Hong Kong, China},
  author = {Reimers, Nils and Gurevych, Iryna},
  booktitle = {Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing ({EMNLP}-{IJCNLP})},
  doi = {10.18653/v1/D19-1410},
  editor = {Inui, Kentaro and Jiang, Jing and Ng, Vincent and Wan, Xiaojun},
  month = {nov},
  pages = {3982--3992},
  publisher = {Association for Computational Linguistics},
  title = {Sentence-{BERT}: Sentence Embeddings using {S}iamese {BERT}-Networks},
  url = {https://aclanthology.org/D19-1410/},
  year = {2019},
}
""",
)

ms_marco_tinybert_l2_v2 = ModelMeta(
    **_MS_MARCO_V2_COMMON,
    name="cross-encoder/ms-marco-TinyBERT-L2-v2",
    revision="81d1926f67cb8eee2c2be17ca9f793c7c3bd20cc",
    n_parameters=4_386_049,
    n_embedding_parameters=3_906_816,
    memory_usage_mb=17,
    embed_dim=128,
    reference="https://huggingface.co/cross-encoder/ms-marco-TinyBERT-L2-v2",
)

ms_marco_minilm_l2_v2 = ModelMeta(
    **_MS_MARCO_V2_COMMON,
    name="cross-encoder/ms-marco-MiniLM-L2-v2",
    revision="1b5cd67b15209f24824c50370e0397743aa9b787",
    n_parameters=15_615_745,
    n_embedding_parameters=11_720_448,
    memory_usage_mb=60,
    embed_dim=384,
    reference="https://huggingface.co/cross-encoder/ms-marco-MiniLM-L2-v2",
    adapted_from="cross-encoder/ms-marco-MiniLM-L12-v2",
)

ms_marco_minilm_l4_v2 = ModelMeta(
    **_MS_MARCO_V2_COMMON,
    name="cross-encoder/ms-marco-MiniLM-L4-v2",
    revision="777b2f369bc1c2f850df8bd367ed1654bda4497b",
    n_parameters=19_164_673,
    n_embedding_parameters=11_720_448,
    memory_usage_mb=73,
    embed_dim=384,
    reference="https://huggingface.co/cross-encoder/ms-marco-MiniLM-L4-v2",
    adapted_from="cross-encoder/ms-marco-MiniLM-L12-v2",
)

ms_marco_minilm_l6_v2 = ModelMeta(
    **_MS_MARCO_V2_COMMON,
    name="cross-encoder/ms-marco-MiniLM-L6-v2",
    revision="c5ee24cb16019beea0893ab7796b1df96625c6b8",
    n_parameters=22_713_601,
    n_embedding_parameters=11_720_448,
    memory_usage_mb=87,
    embed_dim=384,
    reference="https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2",
    adapted_from="cross-encoder/ms-marco-MiniLM-L12-v2",
)

ms_marco_minilm_l12_v2 = ModelMeta(
    **_MS_MARCO_V2_COMMON,
    name="cross-encoder/ms-marco-MiniLM-L12-v2",
    revision="7b0235231ca2674cb8ca8f022859a6eba2b1c968",
    n_parameters=33_360_385,
    n_embedding_parameters=11_720_448,
    memory_usage_mb=127,
    embed_dim=384,
    reference="https://huggingface.co/cross-encoder/ms-marco-MiniLM-L12-v2",
)
