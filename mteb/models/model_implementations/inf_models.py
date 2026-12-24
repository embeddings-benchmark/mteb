from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import (
    ModelMeta,
    ScoringFunction,
)
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

_INF_PRO_QUERY_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

_inf_pro_prompts = {
    "AppsRetrieval": _INF_PRO_QUERY_INSTRUCTION,
    "COIRCodeSearchNetRetrieval": _INF_PRO_QUERY_INSTRUCTION,
    "CodeFeedbackMT": _INF_PRO_QUERY_INSTRUCTION,
    "CodeFeedbackST": _INF_PRO_QUERY_INSTRUCTION,
    "CodeSearchNetCCRetrieval": _INF_PRO_QUERY_INSTRUCTION,
    "CodeSearchNetRetrieval": _INF_PRO_QUERY_INSTRUCTION,
    "CodeTransOceanContest": _INF_PRO_QUERY_INSTRUCTION,
    "CodeTransOceanDL": _INF_PRO_QUERY_INSTRUCTION,
    "CosQA": _INF_PRO_QUERY_INSTRUCTION,
    "StackOverflowQA": _INF_PRO_QUERY_INSTRUCTION,
    "SyntheticText2SQL": _INF_PRO_QUERY_INSTRUCTION,
    "CodeEditSearchRetrieval": _INF_PRO_QUERY_INSTRUCTION,
}

inf_retriever_v1_training_data = {
    # eng_Latn
    "ArguAna",
    "CQADupstackRetrieval",
    "ClimateFEVER",
    "DBPedia",
    "FEVER",
    "FiQA2018",
    "HotpotQA",
    "MSMARCO",
    "NFCorpus",
    "NQ",
    "QuoraRetrieval",
    "SCIDOCS",
    "SciFact",
    "TRECCOVID",
    "Touche2020",
    # and other private data of INF TECH (not in MTEB),
    #
    # zho_Hans
    "CmedqaRetrieval",
    "CovidRetrieval",
    "DuRetrieval",
    "EcomRetrieval",
    "MMarcoRetrieval",
    "MedicalRetrieval",
    "T2Retrieval",
    "VideoRetrieval",
    # and other private data of INF TECH (not in MTEB),
}

INF_RETRIEVER_CITATION = """@misc{yang_inf-retriever-v1_2025,
  author       = {Junhan Yang and Jiahe Wan and Yichen Yao and Wei Chu and Yinghui Xu and Yuan Qi},
  title        = {inf-retriever-v1 (Revision 5f469d7)},
  year         = 2025,
  url          = {https://huggingface.co/infly/inf-retriever-v1},
  doi          = {10.57967/hf/4262},
  publisher    = {Hugging Face}
}"""

inf_retriever_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs=dict(
        # The remote modeling_qwen.py calls DynamicCache.get_usable_length(),
        # which newer transformers 4.x releases no longer have; encoding never
        # needs the KV cache. It also reads config.rope_theta, gone in transformers 5.
        config_kwargs={"use_cache": False},
        trust_remote_code=True,
    ),
    name="infly/inf-retriever-v1",
    model_type=["dense"],
    languages=["eng-Latn", "zho-Hans"],
    open_weights=True,
    revision="cb70ca7c31dfa866b2eff2dad229c144d8ddfd91",
    release_date="2024-12-24",  # initial commit of hf model.
    n_parameters=7_069_121_024,
    n_embedding_parameters=543499264,
    memory_usage_mb=13483,
    embed_dim=3584,
    license="apache-2.0",
    max_tokens=32768,
    reference="https://huggingface.co/infly/inf-retriever-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    adapted_from="Alibaba-NLP/gte-Qwen2-7B-instruct",
    public_training_code=None,
    public_training_data=None,
    training_datasets=inf_retriever_v1_training_data,
    extra_requirements_groups=["transformers<5"],
    citation=INF_RETRIEVER_CITATION,
)

inf_retriever_v1_1_5b = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="infly/inf-retriever-v1-1.5b",
    model_type=["dense"],
    languages=["eng-Latn", "zho-Hans"],
    open_weights=True,
    revision="c9c05c2dd50707a486966ba81703021ae2094a06",
    release_date="2025-02-08",  # initial commit of hf model.
    n_parameters=1_543_268_864,
    n_embedding_parameters=232_928_256,
    memory_usage_mb=2944,
    embed_dim=1536,
    license="apache-2.0",
    max_tokens=32768,
    reference="https://huggingface.co/infly/inf-retriever-v1-1.5b",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    adapted_from="Alibaba-NLP/gte-Qwen2-1.5B-instruct",
    public_training_code=None,
    public_training_data=None,
    training_datasets=inf_retriever_v1_training_data,
    # the config sets is_causal=False, which older versions ignore
    extra_requirements_groups=["transformers>=5.2.0"],
    citation=INF_RETRIEVER_CITATION,
)

inf_retriever_v1_1_5b_pro = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template="Instruct: {instruction}\nQuery: ",
        apply_instruction_to_passages=False,
        prompts_dict=_inf_pro_prompts,
        max_seq_length=8192,
    ),
    name="infly/inf-retriever-v1-1.5b-pro",
    model_type=["dense"],
    languages=["eng-Latn", "zho-Hans"],
    open_weights=True,
    revision="f26a3ce76935f813728aa1d982376bfcdfc6f773",
    release_date="2026-12-11",
    n_parameters=1_543_268_864,
    n_embedding_parameters=232_928_256,
    memory_usage_mb=2944,
    embed_dim=1536,
    license="apache-2.0",
    max_tokens=32768,
    reference="https://huggingface.co/infly/inf-retriever-v1-1.5b-pro",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    adapted_from="Qwen/Qwen2.5-1.5B-Instruct",
    public_training_code=None,
    public_training_data=None,
    training_datasets=inf_retriever_v1_training_data
    | {
        "AppsRetrieval",
        "COIRCodeSearchNetRetrieval",
        "CodeFeedbackMT",
        "CodeFeedbackST",
        "CodeSearchNetCCRetrieval",
        "CodeSearchNetRetrieval",
        "CodeTransOceanContest",
        "CodeTransOceanDL",
        "CosQA",
        "StackOverflowQA",
        "SyntheticText2SQL",
    },
    citation=None,
    # the config sets is_causal=False, which older versions ignore
    extra_requirements_groups=["transformers>=5.2.0"],
)
