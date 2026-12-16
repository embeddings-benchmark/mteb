from __future__ import annotations

import time
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal, TypeVar

import numpy as np
from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    SentenceTransformerEncoderWrapper,
)
from mteb.types import OutputDType, PromptType

T = TypeVar("T")

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput

VOYAGE_MULTILINGUAL_LANGUAGES = [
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

VOYAGE_TRAINING_DATA = set(
    # Self-reported (message from VoyageAI member)
    # synthetic data
)

# The missing values are translated to themselves
VOYAGE_DTYPE_TRANSLATION = {
    "float32": "float",
    "bf16": "float",
}

# Total token limits per model based on VoyageAI documentation
VOYAGE_TOTAL_TOKEN_LIMITS = {
    "voyage-4-large": 120_000,
    "voyage-4": 320_000,
    "voyage-4-lite": 1_000_000,
    "voyage-3.5-lite": 1_000_000,
    "voyage-3.5": 320_000,
    "voyage-2": 320_000,
    "voyage-3-large": 120_000,
    "voyage-code-4": 120_000,
    "voyage-code-3": 120_000,
    "voyage-large-2-instruct": 120_000,
    "voyage-finance-2": 120_000,
    "voyage-multilingual-2": 120_000,
    "voyage-law-2": 120_000,
    "voyage-large-2": 120_000,
    "voyage-3": 120_000,
    "voyage-3-lite": 120_000,
    "voyage-code-2": 120_000,
    "voyage-3-m-exp": 120_000,
}

OUTPUT_TYPES = [
    OutputDType.FLOAT32,  # default; the quantized types are opt-in via the API
    OutputDType.INT8,
    OutputDType.UINT8,
    OutputDType.BINARY,
]


def token_limit(
    max_tpm: int, interval: int = 60
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    limit_interval_start_ts = time.time()
    used_tokens = 0

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            nonlocal limit_interval_start_ts, used_tokens

            result = func(*args, **kwargs)
            used_tokens += result.total_tokens

            current_time = time.time()
            if current_time - limit_interval_start_ts > interval:
                limit_interval_start_ts = current_time
                used_tokens = 0

            if used_tokens > max_tpm:
                time.sleep(interval - (current_time - limit_interval_start_ts))
                used_tokens = 0
            return result

        return wrapper

    return decorator


def rate_limit(
    max_rpm: int, interval: int = 60
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    request_interval = interval / max_rpm
    previous_call_ts: float | None = None

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            current_time = time.time()
            nonlocal previous_call_ts
            if (
                previous_call_ts is not None
                and current_time - previous_call_ts < request_interval
            ):
                time.sleep(request_interval - (current_time - previous_call_ts))

            result = func(*args, **kwargs)
            previous_call_ts = time.time()
            return result

        return wrapper

    return decorator


class VoyageModel(AbsEncoder):
    def __init__(
        self,
        model_name: str,
        max_retries: int = 5,
        max_rpm: int = 300,
        max_tpm: int = 1_000_000,
        max_tokens: int | None = None,
        model_prompts: dict[str, str] | None = None,
        output_dtype: str | None = None,
        api_model_name: str | None = None,
        evolved_prompts: bool = False,
        **kwargs: Any,
    ) -> None:
        import voyageai

        self._client = voyageai.Client(max_retries=max_retries)
        self._embed_func = rate_limit(max_rpm)(token_limit(max_tpm)(self._client.embed))

        if api_model_name:
            self._model_name = api_model_name
        else:
            self._model_name = model_name.rsplit("/", maxsplit=1)[-1].split(maxsplit=1)[
                0
            ]
        self._evolved_prompts = evolved_prompts
        self._max_tpm = max_tpm
        self._max_tokens = max_tokens
        self.model_prompts = self.validate_task_to_prompt_name(model_prompts)
        self.output_dtype = output_dtype
        self._max_tokens_per_batch = VOYAGE_TOTAL_TOKEN_LIMITS.get(
            self._model_name, 120_000
        )

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        batch_size: int = 1_000,  # https://docs.voyageai.com/reference/embeddings-api
        **kwargs: Any,
    ) -> Array:
        prompt_name = self.get_prompt_name(task_metadata, prompt_type)
        input_type = self.model_prompts.get(prompt_name, "document")
        sentences = [text for batch in inputs for text in batch["text"]]

        if self._evolved_prompts:
            dataset_name = task_metadata.name
            if input_type == "query":
                template = QUERY_PROMPTS.get(dataset_name, "{text}")
            else:
                template = CORPUS_PROMPTS.get(dataset_name, "{text}")
            sentences = [template.format(text=s) for s in sentences]

        return self._batched_encode(sentences, batch_size, input_type)

    def _batched_encode(
        self,
        sentences: list[str],
        batch_size: int,
        input_type: Literal["query", "document"],
    ) -> Array:
        embeddings, index = [], 0

        output_dtype = VOYAGE_DTYPE_TRANSLATION.get(
            self.output_dtype, self.output_dtype
        )

        pbar = tqdm(total=len(sentences), desc="Encoding sentences")
        while index < len(sentences):
            batch, batch_tokens = [], 0
            while (
                index < len(sentences)
                and len(batch) < batch_size
                and batch_tokens < self._max_tokens_per_batch
            ):
                txt = sentences[index] if len(sentences[index]) > 0 else " "
                n_tokens = len(self._client.tokenize([txt], model=self._model_name)[0])
                if (
                    batch_tokens + n_tokens > self._max_tokens_per_batch
                    and len(batch) > 0
                ):
                    break
                batch_tokens += n_tokens
                batch.append(txt)
                index += 1

            embeddings.extend(
                self._embed_func(
                    texts=batch,
                    model=self._model_name,
                    input_type=input_type,
                    output_dtype=output_dtype,
                    output_dimension=self.mteb_model_meta.embed_dim,
                ).embeddings
            )
            pbar.update(len(batch))

        pbar.close()
        embeddings_array = np.array(embeddings)

        if output_dtype == "binary":
            # Unpack bit-packed embeddings: each byte contains 8 embedding values
            unpacked_embeddings = []
            for embedding in embeddings_array:
                # Convert bytes to bits and unpack
                unpacked = []
                for byte_val in embedding:
                    # Extract 8 bits from each byte (LSB first)
                    for bit_pos in range(8):
                        bit_val = (byte_val >> bit_pos) & 1
                        # Convert 0/1 to -1/1 for binary (signed)
                        unpacked.append(1.0 if bit_val else -1.0)
                unpacked_embeddings.append(unpacked)
            embeddings_array = np.array(unpacked_embeddings, dtype=np.float32)
        elif output_dtype != "float":
            # Convert int8/uint8 embeddings to float32
            embeddings_array = embeddings_array.astype(np.float32)

        return embeddings_array


QUERY_PROMPTS = {
    "AILACasedocs": "{text}",
    "AILAStatutes": "Explore applicable legislative provisions for: {text}",
    "AppsRetrieval": "{text}",
    "CUREv1": "Find targeted clinical knowledge: {text}",
    "ChatDoctorRetrieval": "Consult medical knowledge to address: {text}",
    "DS1000Retrieval": "Locate Python programming solutions to handle the described issue: {text}",
    "FinQARetrieval": "Financial report analysis for query: {text}",
    "FinanceBenchRetrieval": "Compute the necessary financial data from the query: {text}",
    "FreshStackRetrieval": "Programming question addressed on Stack Overflow: {text}",
    "HC3FinanceRetrieval": "Obtain documents that closely reflect the user's finance query: {text}",
    "HumanEvalRetrieval": "Retrieve the Python code that correctly implements the solution: {text}",
    "LegalQuAD": "Locate enforceable legal rules for: {text}",
    "LegalSummarization": "Seek clarity in legal information: {text}",
    "MBPPRetrieval": "Programming task: {text}",
    "MIRACLRetrievalHardNegatives": "Represent this question for retrieving one whole, self-contained encyclopedic reference paragraph, not a passing reference: {text}",
    "WikiSQLRetrieval": "Unveil the SQL instruction to fulfill: {text}",
}

CORPUS_PROMPTS = {
    "AILACasedocs": "Precedent snippet: {text}",
    "AILAStatutes": "Schema of binding legal principles: {text}",
    "AppsRetrieval": "Operational code blueprint: {text}",
    "CUREv1": "Focused study passage: {text}",
    "ChatDoctorRetrieval": "Seek reliable clinical advice: {text}",
    "DS1000Retrieval": "Python code solution: {text}",
    "FinQARetrieval": "Focus on financial tables: {text}",
    "FinanceBenchRetrieval": "{text}",
    "FreshStackRetrieval": "Software insight document: {text}",
    "HC3FinanceRetrieval": "Expert-level finance discussion: {text}",
    "HumanEvalRetrieval": "Python solution: {text}",
    "LegalQuAD": "Relevant statute: {text}",
    "LegalSummarization": "{text}",
    "MBPPRetrieval": "Python function: {text}",
    "MIRACLRetrievalHardNegatives": "Reference passage: {text}",
    "WikiSQLRetrieval": "SQL statement execution: {text}",
}


model_prompts = {
    PromptType.query.value: "query",
    PromptType.document.value: "document",
}

voyage_4_large_2048d_evolved = ModelMeta(
    name="mongodb/voyage-4-large (embed_dim=2048, evolved_prompts=True)",
    model_type=["dense"],
    revision="1",
    release_date="2026-01-15",
    languages=None,
    loader=VoyageModel,
    loader_kwargs=dict(
        max_tokens=32000,
        model_prompts=model_prompts,
        api_model_name="voyage-4-large",
        evolved_prompts=True,
    ),
    max_tokens=32000,
    embed_dim=2048,
    open_weights=False,
    n_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2026/01/15/voyage-4/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    output_dtypes=OUTPUT_TYPES,
    # voyageai needs zstandard, which has no Python 3.15 wheels
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
    adapted_from="mongodb/voyage-4-large (embed_dim=2048)",
    experiment_kwargs=None,
)

voyage_4_large_2048d = ModelMeta(
    name="mongodb/voyage-4-large (embed_dim=2048)",
    model_type=["dense"],
    revision="1",
    release_date="2026-01-15",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        max_tokens=32000,
        model_prompts=model_prompts,
    ),
    max_tokens=32000,
    embed_dim=2048,
    open_weights=False,
    n_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2026/01/15/voyage-4/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_4 = ModelMeta(
    name="mongodb/voyage-4",
    model_type=["dense"],
    revision="1",
    release_date="2026-01-15",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        max_tokens=32000,
        model_prompts=model_prompts,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2026/01/15/voyage-4/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_4_lite = ModelMeta(
    name="mongodb/voyage-4-lite",
    model_type=["dense"],
    revision="1",
    release_date="2026-01-15",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        max_tokens=32000,
        model_prompts=model_prompts,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2026/01/15/voyage-4/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_4_large = ModelMeta(
    name="mongodb/voyage-4-large",
    model_type=["dense"],
    revision="1",
    release_date="2026-01-15",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        max_tokens=32000,
        model_prompts=model_prompts,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2026/01/15/voyage-4/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_3_large = ModelMeta(
    name="mongodb/voyage-3-large",  # Date of publication of this post https://blog.voyageai.com/2025/01/07/voyage-3-large/
    model_type=["dense"],
    revision="1",
    release_date="2025-01-07",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        max_tokens=32000,
        model_prompts=model_prompts,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2025/01/07/voyage-3-large/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    superseded_by="mongodb/voyage-4-large",
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)


voyage_3_5 = ModelMeta(
    name="mongodb/voyage-3.5",
    model_type=["dense"],
    revision="1",
    release_date="2025-01-21",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        max_tokens=32000,
        model_prompts=model_prompts,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2025/05/20/voyage-3-5/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    superseded_by="mongodb/voyage-4",
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_3_5_int8 = ModelMeta(
    name="mongodb/voyage-3.5 (output_dtype=int8)",
    model_type=["dense"],
    revision="1",
    release_date="2025-01-21",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        output_dtype="int8",
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2025/05/20/voyage-3-5/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    adapted_from="mongodb/voyage-3.5",
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_3_5_binary = ModelMeta(
    name="mongodb/voyage-3.5 (output_dtype=binary)",
    model_type=["dense"],
    revision="1",
    release_date="2025-01-21",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        output_dtype="binary",
    ),
    max_tokens=32000,
    embed_dim=1024,  # Same as original after unpacking from bits
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2025/05/20/voyage-3-5/",
    similarity_fn_name="cosine",
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    adapted_from="mongodb/voyage-3.5",
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_large_2_instruct = ModelMeta(
    name="mongodb/voyage-large-2-instruct",
    model_type=["dense"],
    revision="1",
    release_date="2024-05-05",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=16000,
    ),
    max_tokens=16000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2024/05/05/voyage-large-2-instruct-instruction-tuned-and-rank-1-on-mteb/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_finance_2 = ModelMeta(
    name="mongodb/voyage-finance-2",
    model_type=["dense"],
    revision="1",
    release_date="2024-05-30",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=32000,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2024/06/03/domain-specific-embeddings-finance-edition-voyage-finance-2/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_law_2 = ModelMeta(
    name="mongodb/voyage-law-2",
    model_type=["dense"],
    revision="1",
    release_date="2024-04-15",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=16000,
    ),
    max_tokens=16000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2024/04/15/domain-specific-embeddings-and-retrieval-legal-edition-voyage-law-2/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_code_2 = ModelMeta(
    name="mongodb/voyage-code-2",
    model_type=["dense"],
    revision="1",
    release_date="2024-01-23",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=16000,
    ),
    max_tokens=16000,
    embed_dim=1536,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2024/01/23/voyage-code-2-elevate-your-code-retrieval/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_code_3 = ModelMeta(
    name="mongodb/voyage-code-3",
    model_type=["dense"],
    revision="1",
    release_date="2024-12-04",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=32000,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2024/12/04/voyage-code-3/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,  # src: private communication with Voyage
    public_training_code=None,
    public_training_data=None,
    superseded_by="mongodb/voyage-code-4",
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_code_4 = ModelMeta(
    name="mongodb/voyage-code-4",
    model_type=["dense"],
    revision="1",
    release_date="2026-08-13",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=32000,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2026/08/13/voyage-code-4/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    output_dtypes=OUTPUT_TYPES,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)


voyage_large_2 = ModelMeta(
    name="mongodb/voyage-large-2",  # Date of publication of this post https://blog.voyageai.com/2023/10/29/voyage-embeddings/
    model_type=["dense"],
    revision="1",
    release_date="2023-10-29",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=16000,
    ),
    max_tokens=16000,
    embed_dim=1536,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2023/10/29/voyage-embeddings/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_2 = ModelMeta(
    name="mongodb/voyage-2",
    model_type=["dense"],
    revision="1",
    release_date="2023-10-29",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=4000,
    ),
    max_tokens=4000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2023/10/29/voyage-embeddings/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_multilingual_2 = ModelMeta(
    name="mongodb/voyage-multilingual-2",
    model_type=["dense"],
    revision="1",
    release_date="2024-06-10",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=32000,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2024/06/10/voyage-multilingual-2-multilingual-embedding-model/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_3 = ModelMeta(
    name="mongodb/voyage-3",
    model_type=["dense"],
    revision="1",
    release_date="2024-09-18",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=32000,
    ),
    max_tokens=32000,
    embed_dim=1024,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2024/09/18/voyage-3/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_3_lite = ModelMeta(
    name="mongodb/voyage-3-lite",
    model_type=["dense"],
    revision="1",
    release_date="2024-09-18",
    languages=None,  # supported languages not specified
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=32000,
    ),
    max_tokens=32000,
    embed_dim=512,
    open_weights=False,
    n_parameters=None,
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://blog.voyageai.com/2024/09/18/voyage-3/",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    superseded_by="mongodb/voyage-4-lite",
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)

voyage_3_exp = ModelMeta(
    name="mongodb/voyage-3-m-exp",
    model_type=["dense"],
    revision="1",
    release_date="2025-01-08",
    languages=["eng-Latn"],
    loader=VoyageModel,
    loader_kwargs=dict(
        model_prompts=model_prompts,
        max_tokens=32000,
    ),
    max_tokens=32000,
    embed_dim=2048,
    open_weights=False,
    # from their card https://huggingface.co/voyageai/voyage-3-m-exp#model-information
    n_parameters=int(6918 * 1e6),
    n_embedding_parameters=None,
    memory_usage_mb=None,
    license=None,
    reference="https://huggingface.co/voyageai/voyage-3-m-exp",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["API"],
    use_instructions=True,
    training_datasets={
        # MTEB(eng, v1) training data:
        "AmazonPolarityClassification",
        "AmazonReviewsClassification",
        "EmotionClassification",
        "HotpotQA",
        "ImdbClassification",
        "MTOPDomainClassification",
        "MTOPIntentClassification",
        "MindSmallReranking",
        "MassiveIntentClassification",
        "MassiveScenarioClassification",
        "MedrxivClusteringP2P",
        "MedrxivClusteringS2S",
        "STS12",
        "STSBenchmark",
        "StackOverflowDupQuestions",
        "ToxicConversationsClassification",
        "TweetSentimentExtractionClassification",
        "BiorxivClusteringP2P",
        "BiorxivClusteringS2S",
        "Banking77Classification",
        "ArguAna",
        "ArguAna-PL",
        "ArguAna-NL",  # translation not trained on
        "NanoArguAnaRetrieval",
        "STS22",
        "AmazonCounterfactualClassification",
        "ArxivClusteringP2P",
        "ArxivClusteringS2S",
        "NQ",
        "SciFact",
        "QuoraRetrieval",
        "NanoQuoraRetrieval",
        "NQHardNegatives",
        "NanoNQRetrieval",
        "NQ-PL",  # translation not trained on
        "NQ-NL",  # translation not trained on
        "NFCorpus",
        "FEVERHardNegatives",
        "NanoFEVERRetrieval",
        "FEVER-NL",  # translation not trained on
        "FiQA2018-NL",  # translation not trained on
        "BiorxivClusteringP2P.v2",
        "BiorxivClusteringS2S.v2",
        "MedrxivClusteringP2P.v2",
        "MedrxivClusteringS2S.v2",
        "MSMARCO",
        "MSMARCOHardNegatives",
        "NanoMSMARCORetrieval",
        "MSMARCO-PL",  # translation not trained on
        "mMARCO-NL",  # translation not trained on
        "HotpotQA-PL",  # translation not trained on
        "HotpotQA-NL",  # translation not trained on
        "HotpotQAHardNegatives",
        "FEVER",
        "FiQA2018",
        "DBPedia",
        "TRECCOVID",
        "ArxivClusteringP2P.v2",
        "STSBenchmarkMultilingualSTS",  # translated, not trained on
    },
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)


def voyage_4_nano_loader(
    model_name: str, revision: str | None = None, **kwargs: Any
) -> SentenceTransformerEncoderWrapper:
    """Load voyage-4-nano from the Hugging Face Hub.

    The model is registered under the ``mongodb/`` namespace, but its weights are
    still hosted under the ``voyageai`` Hugging Face organisation.
    """
    return SentenceTransformerEncoderWrapper(
        "voyageai/voyage-4-nano", revision=revision, **kwargs
    )


voyage_4_nano = ModelMeta(
    loader=voyage_4_nano_loader,
    loader_kwargs={"trust_remote_code": True},
    name="mongodb/voyage-4-nano",
    model_type=["dense"],
    revision="29e841f72aa70c2802a92aff8c6eeb23229591b0",
    release_date="2026-01-15",
    languages=VOYAGE_MULTILINGUAL_LANGUAGES,
    open_weights=True,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    n_parameters=346_451_968,
    n_embedding_parameters=155_582_464,
    memory_usage_mb=661,
    max_tokens=32000,
    embed_dim=2048,
    license="apache-2.0",
    reference="https://huggingface.co/voyageai/voyage-4-nano",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=VOYAGE_TRAINING_DATA,
    public_training_code=None,
    public_training_data=None,
    extra_requirements_groups=["voyageai>0.3.0,<2.0.0; python_version < '3.15'"],
)
