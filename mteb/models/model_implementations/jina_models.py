from __future__ import annotations

import inspect
import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from mteb.languages import PROGRAMMING_LANGS
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import (
    CrossEncoderWrapper,
    SentenceTransformerEncoderWrapper,
)
from mteb.types import OutputDType, PromptType

if TYPE_CHECKING:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer
    from torch.utils.data import DataLoader
    from typing_extensions import Unpack

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs

logger = logging.getLogger(__name__)

multilingual_langs = [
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

XLMR_LANGUAGES = [
    "afr-Latn",
    "amh-Latn",
    "ara-Latn",
    "asm-Latn",
    "aze-Latn",
    "bel-Latn",
    "bul-Latn",
    "ben-Latn",
    "ben-Beng",
    "bre-Latn",
    "bos-Latn",
    "cat-Latn",
    "ces-Latn",
    "cym-Latn",
    "dan-Latn",
    "deu-Latn",
    "ell-Latn",
    "eng-Latn",
    "epo-Latn",
    "spa-Latn",
    "est-Latn",
    "eus-Latn",
    "fas-Latn",
    "fin-Latn",
    "fra-Latn",
    "fry-Latn",
    "gle-Latn",
    "gla-Latn",
    "glg-Latn",
    "guj-Latn",
    "hau-Latn",
    "heb-Latn",
    "hin-Latn",
    "hin-Deva",
    "hrv-Latn",
    "hun-Latn",
    "hye-Latn",
    "ind-Latn",
    "isl-Latn",
    "ita-Latn",
    "jpn-Latn",
    "jav-Latn",
    "kat-Latn",
    "kaz-Latn",
    "khm-Latn",
    "kan-Latn",
    "kor-Latn",
    "kur-Latn",
    "kir-Latn",
    "lat-Latn",
    "lao-Latn",
    "lit-Latn",
    "lav-Latn",
    "mlg-Latn",
    "mkd-Latn",
    "mal-Latn",
    "mon-Latn",
    "mar-Latn",
    "msa-Latn",
    "mya-Latn",
    "nep-Latn",
    "nld-Latn",
    "nob-Latn",
    "orm-Latn",
    "ori-Latn",
    "pan-Latn",
    "pol-Latn",
    "pus-Latn",
    "por-Latn",
    "ron-Latn",
    "rus-Latn",
    "san-Latn",
    "snd-Latn",
    "sin-Latn",
    "slk-Latn",
    "slv-Latn",
    "som-Latn",
    "sqi-Latn",
    "srp-Latn",
    "sun-Latn",
    "swe-Latn",
    "swa-Latn",
    "tam-Latn",
    "tam-Taml",
    "tel-Latn",
    "tel-Telu",
    "tha-Latn",
    "tgl-Latn",
    "tur-Latn",
    "uig-Latn",
    "ukr-Latn",
    "urd-Latn",
    "urd-Arab",
    "uzb-Latn",
    "vie-Latn",
    "xho-Latn",
    "yid-Latn",
    "zho-Hant",
    "zho-Hans",
]

JINARerankerV3_TRAINING_DATA = {
    "MIRACLRetrieval",
    "MIRACLRetrievalHardNegatives",
    "MIRACLReranking",
    "CMedQAv1-reranking",
    "CMedQAv2-reranking",
    "MrTidyRetrieval",
    "T2Reranking",
    "MSMARCO",
    "MSMARCOHardNegatives",
    "NQ",
    "NQHardNegatives",
    "HotpotQA",
    "HotpotQAHardNegatives",
    "T2Retrieval",
    "DuRetrieval",
    "MMarcoReranking",
    "CornStack",
    "MultiLongDocRetrieval",
    "StackOverflowQA",
}

JinaV4_TRAINING_DATA = {
    "MSMARCO",
    "MSMARCOHardNegatives",
    "NanoMSMARCORetrieval",
    "mMARCO-NL",  # translation not trained on
    "NQ",
    "NQHardNegatives",
    "NanoNQRetrieval",
    "NQ-PL",  # translation not trained on
    "NQ-NL",  # translation not trained on
    "STS12",
    "SICK-R",
    "CodeSearchNetRetrieval",
    "CodeFeedbackST",
    "CodeFeedbackMT",
    "AppsRetrieval",
    "StackOverflowQA",
    "CornStack",
    "VDRMultilingualRetrieval",
    # from https://huggingface.co/datasets/vidore/colpali_train_set
    "VidoreDocVQARetrieval",
    "VidoreInfoVQARetrieval",
    "VidoreTatdqaRetrieval",
    "VidoreArxivQARetrieval",
    # "other", # inhouse dataset including synthetic datasets
}


class JinaRerankerV3Wrapper(CrossEncoderWrapper):
    """Wrapper integration for MTEB."""

    def __init__(
        self,
        model: CrossEncoder | str,
        revision: str | None = None,
        device: str | None = None,
        trust_remote_code: bool = True,
        **kwargs: Any,
    ) -> None:
        from sentence_transformers.util import get_device_name
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(
            model,
            revision=revision,
            trust_remote_code=trust_remote_code,
            dtype="auto",
        )

        device = device or get_device_name()

        self.model.to(device)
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
        all_corpus = [text for batch in inputs2 for text in batch["text"]]
        all_queries = [text for batch in inputs1 for text in batch["text"]]

        sentences_count = len(all_corpus)
        query_groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for idx, (query, doc) in enumerate(zip(all_queries, all_corpus, strict=True)):
            query_groups[query].append((idx, doc))

        rerank_parameters = inspect.signature(self.model.rerank).parameters
        rerank_kwargs = {}
        if "max_query_length" in rerank_parameters:
            rerank_kwargs["max_query_length"] = 3072
        if "max_doc_length" in rerank_parameters:
            rerank_kwargs["max_doc_length"] = 2048

        results = np.zeros(sentences_count, dtype=np.float32)
        for query, doc_infos in query_groups.items():
            original_indices, docs = zip(*doc_infos, strict=True)

            scores = self.model.rerank(query, list(docs), **rerank_kwargs)
            for scr in scores:
                original_idx = original_indices[scr["index"]]
                results[original_idx] = float(scr["relevance_score"])

        return results


class JinaWrapper(SentenceTransformerEncoderWrapper):
    """following the hf model card documentation."""

    jina_task_to_prompt: ClassVar[dict[str, str]] = {
        "retrieval.query": "Represent the query for retrieving evidence documents: ",
        "retrieval.passage": "Represent the document for retrieval: ",
    }

    def __init__(
        self,
        model: str,
        revision: str,
        device: str | None = None,
        model_prompts: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model, revision, device=device, model_prompts=model_prompts, **kwargs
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

        prompt_name = self.get_prompt_name(task_metadata, prompt_type)
        if prompt_name:
            logger.info(
                f"Using prompt_name={prompt_name} for task={task_metadata.name} prompt_type={prompt_type}"
            )
        else:
            logger.info(
                f"No model prompts found for task={task_metadata.name} prompt_type={prompt_type}"
            )
        sentences = [text for batch in inputs for text in batch["text"]]

        logger.info(f"Encoding {len(sentences)} sentences.")

        jina_task_name = self.model_prompts.get(prompt_name, None)

        embeddings = self.model.encode(
            sentences,
            task=jina_task_name,
            prompt=self.jina_task_to_prompt.get(jina_task_name, None),
            **kwargs,
        )

        if isinstance(embeddings, torch.Tensor):
            # sometimes in kwargs can be return_tensors=True
            embeddings = embeddings.cpu().detach().float().numpy()
        return embeddings


SUPPORTED_VECTOR_TYPES = ("single_vector", "multi_vector")


class JinaV4Wrapper(AbsEncoder):
    """following the hf model card documentation."""

    _mteb_model_meta: ModelMeta | None = None

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        device_map: str | None = None,
        torch_dtype: OutputDType | torch.dtype = OutputDType.BF16,
        attn_implementation: str = "sdpa",
        trust_remote_code: bool = True,
        model_prompts: dict[str, str] | None = None,
        vector_type: Literal[SUPPORTED_VECTOR_TYPES] = "single_vector",
        **kwargs: Any,
    ) -> None:
        import torch

        if isinstance(torch_dtype, OutputDType):
            torch_dtype = torch_dtype.get_dtype()

        device = device_map or device

        self.device = device or (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )

        from transformers import AutoModel

        if vector_type not in SUPPORTED_VECTOR_TYPES:
            raise ValueError(
                f"vector_type must be one of {SUPPORTED_VECTOR_TYPES}, got {vector_type!r}"
            )

        self.model = AutoModel.from_pretrained(
            model,
            device_map=self.device,
            trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype,
            attn_implementation=attn_implementation,
            revision=revision,
        ).eval()
        self.model_prompts = model_prompts or {}
        self.vector_type = vector_type

    @property
    def mteb_model_meta(self) -> ModelMeta | None:
        return self._mteb_model_meta

    @mteb_model_meta.setter
    def mteb_model_meta(self, meta: ModelMeta | None) -> None:
        if meta is not None and self.vector_type == "multi_vector":
            meta = meta.model_copy(update={"model_type": ["late-interaction"]})
        self._mteb_model_meta = meta

    def _resolve_task_parameters(
        self, task_metadata: TaskMetadata, prompt_type: PromptType | None = None
    ) -> tuple[str, str, str]:
        """Resolve task parameters from task_name and prompt_type.

        Returns:
            tuple: (base_task, prompt_name_param, task_type)
        """
        task_type = self.get_prompt_name(task_metadata, prompt_type)
        jina_task_name = self.model_prompts.get(task_type) if task_type else None

        # Determine prompt name parameter
        if jina_task_name and "query" in jina_task_name:
            prompt_name_param = "query"
        elif jina_task_name and "passage" in jina_task_name:
            prompt_name_param = "passage"
        else:
            prompt_name_param = "query"  # default fallback

        jina_task_name = get_programming_task_override(task_metadata, jina_task_name)
        # Extract base task (e.g., "retrieval" from "retrieval.query")
        base_task = jina_task_name.split(".")[0] if jina_task_name else "retrieval"

        return base_task, prompt_name_param, task_type

    @staticmethod
    def _log_task_info(
        task_name: str,
        prompt_type: PromptType | None,
        prompt_name: str | None,
        sentences_count: int,
    ) -> None:
        """Log task and prompt information."""
        if prompt_name:
            logger.info(f"Using {prompt_name=} for {task_name=} {prompt_type=}")
        else:
            logger.info(f"No model prompts found for {task_name=} {prompt_type=}")
        logger.info(f"Encoding {sentences_count} sentences.")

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

        text_embeddings = None
        image_embeddings = None
        if "text" in inputs.dataset.features:
            text_embeddings = self.get_text_embeddings(
                inputs,
                task_metadata=task_metadata,
                prompt_type=prompt_type,
                **kwargs,
            )
        if "image" in inputs.dataset.features:
            image_embeddings = self.get_image_embeddings(
                inputs,
                task_metadata=task_metadata,
                prompt_type=prompt_type,
                **kwargs,
            )

        if text_embeddings is not None and image_embeddings is not None:
            if len(text_embeddings) != len(image_embeddings):
                raise ValueError(
                    "The number of texts and images must have the same length"
                )
            if self.vector_type == "multi_vector":
                embeddings = [
                    torch.cat([text_emb, image_emb], dim=0)
                    for text_emb, image_emb in zip(
                        text_embeddings, image_embeddings, strict=True
                    )
                ]
            else:
                # `encode_text`/`encode_image` return a list with one vector per
                # input, so the two lists must be fused per example rather than
                # concatenated - otherwise one input yields two embeddings.
                embeddings = torch.nn.functional.normalize(
                    torch.stack(list(text_embeddings))
                    + torch.stack(list(image_embeddings)),
                    p=2,
                    dim=-1,
                )
        elif text_embeddings is not None:
            embeddings = text_embeddings
        elif image_embeddings is not None:
            embeddings = image_embeddings
        else:
            raise ValueError

        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().detach().float().numpy()
        elif (
            isinstance(embeddings, (list, tuple))
            and embeddings
            and isinstance(embeddings[0], torch.Tensor)
        ):
            if self.vector_type == "multi_vector":
                # Multi-vector embeddings have one vector per token or image patch.
                # Their sequence lengths vary by input, so they must remain ragged.
                embeddings = [e.cpu().detach().float() for e in embeddings]
            else:
                # Single-vector embeddings all have the same size.
                embeddings = (
                    torch.stack(list(embeddings)).cpu().detach().float().numpy()
                )
        return embeddings

    def get_text_embeddings(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None = None,
        batch_size: int = 32,
        return_numpy: bool = False,
        **kwargs: Any,
    ) -> Array:
        import torch

        prompt_name = self.get_prompt_name(task_metadata, prompt_type)
        if prompt_name:
            logger.info(
                f"Using prompt_name={prompt_name} for task={task_metadata.name} prompt_type={prompt_type}"
            )
        sentences = [text for batch in inputs for text in batch["text"]]

        prompt_name = self.get_prompt_name(task_metadata, prompt_type)
        self._log_task_info(
            task_metadata.name, prompt_type, prompt_name, len(sentences)
        )

        # Resolve task parameters
        base_task, prompt_name_param, _ = self._resolve_task_parameters(
            task_metadata, prompt_type
        )

        with torch.no_grad():
            return self.model.encode_text(
                texts=sentences,
                batch_size=batch_size,
                return_multivector=self.vector_type == "multi_vector",
                prompt_name=prompt_name_param,
                task=base_task,
                return_numpy=return_numpy,
            )

    def get_image_embeddings(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        prompt_type: PromptType | None = None,
        max_pixels: int = 37788800,
        return_numpy: bool = False,
        **kwargs: Any,
    ) -> Array:
        # Resolve task parameters
        base_task, _, _ = self._resolve_task_parameters(task_metadata, prompt_type)

        all_images = [text for batch in inputs for text in batch["image"]]

        batch_size = 1
        return self.model.encode_image(
            images=all_images,
            batch_size=batch_size,
            max_pixels=max_pixels,
            return_multivector=self.vector_type == "multi_vector",
            task=base_task,
            return_numpy=return_numpy,
        )

    # Passthrough: ndarray/list are converted, anything else is returned unchanged.
    @staticmethod
    def _convert_to_torch_if_needed(
        embeddings: Any,  # noqa: ANN401
    ) -> torch.Tensor | list[Any] | Any:  # noqa: ANN401
        """Convert numpy arrays to torch tensors if needed."""
        import torch

        if isinstance(embeddings, np.ndarray):
            return torch.from_numpy(embeddings)
        if isinstance(embeddings, list):
            # Handle list of numpy arrays or tensors
            converted = []
            for emb in embeddings:
                if isinstance(emb, np.ndarray):
                    converted.append(torch.from_numpy(emb))
                else:
                    converted.append(emb)
            return converted
        return embeddings

    def similarity(self, a: Array, b: Array) -> Array:
        """Compute similarity between embeddings.

        Args:
            a: First embedding
            b: Second embedding
        """
        a_torch = self._convert_to_torch_if_needed(a)
        b_torch = self._convert_to_torch_if_needed(b)

        if self.vector_type == "single_vector":
            return self.score_single_vector(a_torch, b_torch)
        if self.vector_type == "multi_vector":
            return self.score_multi_vector(a_torch, b_torch)
        raise ValueError(
            "vector_type must be one of the following: [`single_vector`, `multi_vector`]"
        )

    def score_single_vector(
        self,
        qs: torch.Tensor | list[torch.Tensor],
        ps: torch.Tensor | list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute the dot product score for the given single-vector query and passage embeddings."""
        import torch

        device = self.model.device

        if len(qs) == 0:
            raise ValueError("No queries provided")
        if len(ps) == 0:
            raise ValueError("No passages provided")

        # Normalize inputs to 2D tensors
        def normalize_input(x: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
            if isinstance(x, torch.Tensor):
                return x.unsqueeze(0) if x.ndim == 1 else x
            # list
            return torch.stack(x) if len(x) > 1 else x[0].unsqueeze(0)

        qs_stacked = normalize_input(qs).to(device)
        ps_stacked = normalize_input(ps).to(device)
        scores = (
            torch.einsum("bd,cd->bc", qs_stacked, ps_stacked).to(torch.float32).cpu()
        )
        return scores

    def score_multi_vector(
        self,
        qs: list[torch.Tensor],
        ps: list[torch.Tensor],
        batch_size: int = 16,
    ) -> torch.Tensor:
        """Compute the MaxSim score (ColBERT-like) for the given multi-vector query and passage embeddings."""
        import torch

        device = self.model.device

        if len(qs) == 0:
            raise ValueError("No queries provided")
        if len(ps) == 0:
            raise ValueError("No passages provided")

        scores_list: list[torch.Tensor] = []

        for i in range(0, len(qs), batch_size):
            scores_batch = []
            qs_batch = torch.nn.utils.rnn.pad_sequence(
                qs[i : i + batch_size], batch_first=True, padding_value=0
            ).to(device)
            for j in range(0, len(ps), batch_size):
                ps_batch = torch.nn.utils.rnn.pad_sequence(
                    ps[j : j + batch_size], batch_first=True, padding_value=0
                ).to(device)
                scores_batch.append(
                    torch.einsum("bnd,csd->bcns", qs_batch, ps_batch)
                    .max(dim=3)[0]
                    .sum(dim=2)
                )
            scores_batch = torch.cat(scores_batch, dim=1).cpu()
            scores_list.append(scores_batch)

        scores = torch.cat(scores_list, dim=0)
        if scores.shape[0] != len(qs):
            raise ValueError(f"Expected {len(qs)} scores, got {scores.shape[0]}")

        scores = scores.to(torch.float32)
        return scores


def get_programming_task_override(
    task_name: TaskMetadata, current_task_name: str | None
) -> str | None:
    """Check if task involves programming content and override with 'code' task if so.

    Args:
        task_name: Original task name to check
        current_task_name: Current Jina task name

    Returns:
        'code' if programming-related task detected, otherwise current_task_name
    """
    # Check various indicators for programming content
    has_code_language = any(lang.endswith("-Code") for lang in task_name.eval_langs)
    has_programming_language = any(
        lang in PROGRAMMING_LANGS for lang in task_name.languages
    )
    has_programming_domain = any(
        domain == "Programming" for domain in task_name.domains
    )

    if has_code_language or has_programming_language or has_programming_domain:
        return "code"

    return current_task_name


class JinaV5TextWrapper(SentenceTransformerEncoderWrapper):
    """following the hf model card documentation."""

    def __init__(
        self,
        model: str,
        revision: str,
        device: str | None = None,
        model_prompts: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model, revision, device=device, model_prompts=model_prompts, **kwargs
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
        prompt_name = self.get_prompt_name(task_metadata, prompt_type)
        if prompt_name:
            logger.info(
                f"Using prompt_name={prompt_name} for task={task_metadata.name} prompt_type={prompt_type}"
            )
        else:
            logger.info(
                f"No model prompts found for task={task_metadata.name} prompt_type={prompt_type}"
            )
        sentences = [text for batch in inputs for text in batch["text"]]

        logger.info(f"Encoding {len(sentences)} sentences.")

        jina_task_name = None
        if self.model_prompts and prompt_name:
            jina_task_name = self.model_prompts.get(prompt_name, None)

        task = jina_task_name if jina_task_name else "retrieval"
        prompt = (
            "Query: "
            if prompt_type and prompt_type == PromptType.query
            else "Document: "
        )

        embeddings = self.model.encode(sentences, task=task, prompt=prompt, **kwargs)

        return embeddings


# Default routing from mteb's simplified_task_type to the Jina v5 omni LoRA
# adapter. Concrete MTEB types whose harness routing diverges from this default
# go in the ModelMeta's `model_prompts` dict (which takes precedence).
_SIMPLIFIED_TO_JINA_TASK = {
    "retrieval": "retrieval",
    "clustering": "clustering",
    "classification": "classification",
    "semantic-similarity": "text-matching",
    "pair-classification": "text-matching",
}


# Per-MTEB-type adapter routing for omni-{small,nano}. Tasks not listed fall
# back to task_metadata.simplified_task_type via _SIMPLIFIED_TO_JINA_TASK.
_OMNI_MODEL_PROMPTS = {
    "Retrieval": "retrieval",
    "Clustering": "clustering",
    "Classification": "classification",
    "STS": "text-matching",
    "PairClassification": "text-matching",
    "BitextMining": "text-matching",
    "MultilabelClassification": "classification",
    "Reranking": "retrieval",
    "Summarization": "text-matching",
    "InstructionReranking": "retrieval",
    "ImageClassification": "retrieval",
    "ZeroShotClassification": "retrieval",
    "AudioClassification": "retrieval",
    "AudioZeroshotClassification": "retrieval",
    "AudioMultilabelClassification": "retrieval",
    "VideoClassification": "retrieval",
    "VideoZeroshotClassification": "retrieval",
    "Compositionality": "clustering",
    "AudioPairClassification": "retrieval",
    "ImageClustering": "text-matching",
}

# v5.1 omni: only the MTEB types whose adapter differs from the
# simplified_task_type default in _SIMPLIFIED_TO_JINA_TASK.
_OMNI_V5_1_MODEL_PROMPTS = {
    "ZeroShotClassification": "retrieval",
    "AudioClassification": "retrieval",
    "AudioZeroshotClassification": "text-matching",
    "AudioMultilabelClassification": "retrieval",
    "AudioReranking": "clustering",
    "VideoZeroshotClassification": "text-matching",
    "VisionCentricQA": "clustering",
}


def _video_frames_to_channels_last(
    video: Any,  # noqa: ANN401 -- any frame container; only tensors are permuted, others pass through
) -> Any:  # noqa: ANN401
    """torchcodec frame batches are (T, C, H, W) uint8; the model's remote code
    detects video only for channels-last (T, H, W, 3|4) arrays and would
    otherwise stringify the tensor and embed it as text."""
    import torch

    if (
        isinstance(video, torch.Tensor)
        and video.ndim == 4
        and video.shape[1] in {3, 4}
        and video.shape[-1] not in {3, 4}
    ):
        return video.permute(0, 2, 3, 1).contiguous().cpu().numpy()
    return video


class JinaV5OmniWrapper(SentenceTransformerEncoderWrapper):
    def __init__(
        self,
        model: str | SentenceTransformer,
        revision: str | None = None,
        text_matching_media_prompt: str = "",
        **kwargs: Any,
    ) -> None:
        self.text_matching_media_prompt = text_matching_media_prompt
        if isinstance(model, str):
            from transformers import AutoVideoProcessor

            # custom_st's _align_eval_processor only sets the video size when it is
            # a dict; on transformers 5 it is a SizeDict, so pass a video processor
            # with the eval sizes (processor-level size kwargs are overridden by
            # the image min/max pixels custom_st passes)
            # https://huggingface.co/jinaai/jina-embeddings-v5-omni-small/blob/dfdcc361ec47c69a5afcd81e4bd148abb9d0568e/custom_st.py#L301-L319
            video_processor = AutoVideoProcessor.from_pretrained(
                model,
                revision=revision,
                trust_remote_code=True,
                size={
                    "longest_edge": 12_845_056,  # EVAL_VIDEO_MAX_PIXELS
                    "shortest_edge": 262_144,  # EVAL_IMAGE_MIN_PIXELS
                },
            )
            kwargs["processor_kwargs"] = kwargs.get("processor_kwargs", {}) | {
                "video_processor": video_processor
            }
        super().__init__(model, revision=revision, **kwargs)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Unpack[EncodeKwargs],
    ) -> Array:
        import torch

        has_video = "video" in inputs.dataset.features
        has_audio = "audio" in inputs.dataset.features
        if has_video:
            from mteb.models.modality_collators import VideoCollator

            inputs.collate_fn = VideoCollator(
                target_sampling_rate=self.target_sampling_rate or 16000,
                fps=self.fps,
                max_frames=self.max_frames,
                num_frames=self.num_frames,
                max_samples=self.max_samples,
            )
        elif has_audio:
            from mteb.models.modality_collators import AudioCollator

            inputs.collate_fn = AudioCollator(
                target_sampling_rate=self.target_sampling_rate or 16000,
                max_samples=self.max_samples,
            )

        # Resolve adapter: per-type model_prompts override, else simplified fallback.
        prompt_name = self.get_prompt_name(task_metadata, prompt_type)
        jina_task_name = (
            self.model_prompts.get(prompt_name, None)
            if self.model_prompts and prompt_name
            else None
        )
        if jina_task_name is None:
            jina_task_name = _SIMPLIFIED_TO_JINA_TASK.get(
                task_metadata.simplified_task_type
            )
        task = jina_task_name or "retrieval"
        if (has_video or has_audio) and task != "retrieval":
            prompt = self.text_matching_media_prompt if task == "text-matching" else ""
        else:
            prompt = (
                "Query: "
                if prompt_type and prompt_type == PromptType.query
                else "Document: "
            )

        logger.info(
            f"Using prompt=`{prompt}` and task={task} for task={task_metadata.name} prompt_type={prompt_type}"
        )

        all_embeddings = []
        modality_keys = ("text", "image", "audio", "video")
        for batch in inputs:
            if "audio" in batch:
                batch["audio"] = [
                    a["array"] if isinstance(a, dict) and "array" in a else a
                    for a in batch["audio"]
                ]
            if "video" in batch:
                batch["video"] = [
                    _video_frames_to_channels_last(v) for v in batch["video"]
                ]

            batch_column = next(iter(batch.keys()))
            batch_inputs = []
            for i in range(len(batch[batch_column])):
                parts = [
                    batch[key][i]
                    for key in modality_keys
                    if key in batch and batch[key][i] is not None
                ]
                batch_inputs.append(parts[0] if len(parts) == 1 else tuple(parts))

            if prompt and all(isinstance(x, str) for x in batch_inputs):
                # custom_st's patched encode fetches any text that starts with http(s)://
                embeddings = self.model[0].model.encode(
                    batch_inputs,
                    task=task,
                    prompt_name="query" if prompt == "Query: " else "document",
                    truncate_dim=self.model.truncate_dim,
                    max_length=self.model[0].max_seq_length,
                )
            else:
                embeddings = self.model.encode(
                    batch_inputs,
                    task=task,
                    prompt=prompt,
                    **kwargs,
                )
            if isinstance(embeddings, torch.Tensor):
                embeddings = embeddings.cpu().detach().float()
            all_embeddings.append(embeddings)
        return np.concatenate(all_embeddings, axis=0)


jina_embeddings_v5_text_small = ModelMeta(
    loader=JinaV5TextWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
        model_prompts={
            "Retrieval": "retrieval",
            "Clustering": "clustering",
            "Classification": "classification",
            "STS": "text-matching",
            "PairClassification": "text-matching",
            "BitextMining": "text-matching",
            "MultilabelClassification": "classification",
            "Reranking": "retrieval",
            "Summarization": "text-matching",
            "InstructionReranking": "retrieval",
        },
    ),
    name="jinaai/jina-embeddings-v5-text-small",
    model_type=["dense"],
    modalities=["text"],
    languages=multilingual_langs,
    open_weights=True,
    revision="dd76d535f5447ca3897a9c893fb1e612ead98192",
    release_date="2026-02-17",  # official release date
    n_parameters=596049920,
    n_embedding_parameters=155582464,
    memory_usage_mb=1137.0,
    max_tokens=32768,
    embed_dim=[32, 64, 128, 256, 512, 768, 1024],
    license="cc-by-nc-4.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "safetensors",
    ],
    use_instructions=True,
    reference="https://huggingface.co/jinaai/jina-embeddings-v5-text-small",
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="Qwen/Qwen3-0.6B",
    citation="""@misc{akram_jina-embeddings-v5-text_2026,
      title={jina-embeddings-v5-text: Task-Targeted Embedding Distillation},
      author={Mohammad Kalim Akram and Saba Sturua and Nastia Havriushenko and Quentin Herreros and Michael Günther and Maximilian Werk and Han Xiao},
      year={2026},
      eprint={2602.15547},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2602.15547},
}""",
    extra_requirements_groups=["peft>=0.11.0"],
)


jina_embeddings_v5_text_nano = ModelMeta(
    loader=JinaV5TextWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
        model_prompts={
            "Retrieval": "retrieval",
            "Clustering": "clustering",
            "Classification": "classification",
            "STS": "text-matching",
            "PairClassification": "text-matching",
            "BitextMining": "text-matching",
            "MultilabelClassification": "classification",
            "Reranking": "retrieval",
            "Summarization": "text-matching",
            "InstructionReranking": "retrieval",
        },
    ),
    name="jinaai/jina-embeddings-v5-text-nano",
    model_type=["dense"],
    modalities=["text"],
    languages=multilingual_langs,
    open_weights=True,
    revision="4c1f9846bb85490df1d9e535834cf00ceb33823b",
    release_date="2026-02-17",  # official release date
    n_parameters=211766016,
    n_embedding_parameters=98500608,
    memory_usage_mb=404.0,
    max_tokens=8192,
    embed_dim=[32, 64, 128, 256, 512, 768],
    license="cc-by-nc-4.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "safetensors",
    ],
    use_instructions=True,
    reference="https://huggingface.co/jinaai/jina-embeddings-v5-text-nano",
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="EuroBERT/EuroBERT-210m",
    citation="""@misc{akram_jina-embeddings-v5-text_2026,
      title={jina-embeddings-v5-text: Task-Targeted Embedding Distillation},
      author={Mohammad Kalim Akram and Saba Sturua and Nastia Havriushenko and Quentin Herreros and Michael Günther and Maximilian Werk and Han Xiao},
      year={2026},
      eprint={2602.15547},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2602.15547},
}""",
    extra_requirements_groups=["peft>=0.11.0"],
)


_V5_OMNI_CITATION = """@misc{honicke_jina-embeddings-v5-omni_2026,
      title={jina-embeddings-v5-omni: Geometry-preserving Embeddings via Locked Aligned Towers},
      author={Florian Hönicke and Michael Günther and Andreas Koukounas and Mohammad Kalim Akram and Saba Sturua and Han Xiao},
      year={2026},
      eprint={2605.08384},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2605.08384},
}"""

jina_embeddings_v5_omni_small = ModelMeta(
    loader=JinaV5OmniWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
        # 32 frames, evenly spaced over the clip: the model's inference default
        # (EVAL_VIDEO_NUM_FRAMES=32 in its sentence-transformers code)
        # https://huggingface.co/jinaai/jina-embeddings-v5-omni-small/blob/main/custom_st.py#L39
        fps=None,
        num_frames=32,
        target_sampling_rate=16000,
        # 30 s: audio_config.max_source_positions=1500 frames at 50 Hz
        # https://huggingface.co/jinaai/jina-embeddings-v5-omni-small/blob/main/config.json
        max_samples=30 * 16000,
        model_prompts=_OMNI_MODEL_PROMPTS,
    ),
    name="jinaai/jina-embeddings-v5-omni-small",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=multilingual_langs,
    open_weights=True,
    revision="dfdcc361ec47c69a5afcd81e4bd148abb9d0568e",
    release_date="2026-04-01",
    n_parameters=1626268672,
    n_embedding_parameters=155312128,
    memory_usage_mb=3102,
    max_tokens=32768,
    embed_dim=[32, 64, 128, 256, 512, 768, 1024],
    license="cc-by-nc-4.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "safetensors",
    ],
    use_instructions=True,
    reference="https://huggingface.co/jinaai/jina-embeddings-v5-omni-small",
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="jinaai/jina-embeddings-v5-text-small",
    citation=_V5_OMNI_CITATION,
    extra_requirements_groups=["peft>=0.11.0"],
)


jina_embeddings_v5_omni_nano = ModelMeta(
    loader=JinaV5OmniWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
        # 32 frames, evenly spaced over the clip: the model's inference default
        # (EVAL_VIDEO_NUM_FRAMES=32 in its sentence-transformers code)
        # https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano/blob/main/custom_st.py#L39
        fps=None,
        num_frames=32,
        target_sampling_rate=16000,
        # 30 s: audio_config.max_source_positions=1500 frames at 50 Hz
        # https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano/blob/main/config.json
        max_samples=30 * 16000,
        model_prompts=_OMNI_MODEL_PROMPTS,
    ),
    name="jinaai/jina-embeddings-v5-omni-nano",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=multilingual_langs,
    open_weights=True,
    revision="2b230c93c996e091a45b95af4e3315dd07605ee3",
    release_date="2026-04-01",
    n_parameters=985984512,
    n_embedding_parameters=98503680,
    memory_usage_mb=1881,
    max_tokens=8192,
    embed_dim=[32, 64, 128, 256, 512, 768],
    license="cc-by-nc-4.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "safetensors",
    ],
    use_instructions=True,
    reference="https://huggingface.co/jinaai/jina-embeddings-v5-omni-nano",
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="jinaai/jina-embeddings-v5-text-nano",
    citation=_V5_OMNI_CITATION,
    extra_requirements_groups=["peft>=0.11.0"],
)

_V51_OMNI_LOADER_KWARGS = dict(
    trust_remote_code=True,
    # EVAL_VIDEO_NUM_FRAMES=32 in custom_st.py; audio_config.max_source_positions=1500 frames at 50 Hz = 30 s
    fps=None,
    num_frames=32,
    target_sampling_rate=16000,
    max_samples=30 * 16000,
    model_prompts=_OMNI_V5_1_MODEL_PROMPTS,
    text_matching_media_prompt="Document: ",
)

jina_embeddings_v51_omni_small = ModelMeta(
    loader=JinaV5OmniWrapper,
    loader_kwargs=_V51_OMNI_LOADER_KWARGS,
    name="jinaai/jina-embeddings-v5.1-omni-small",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=multilingual_langs,
    open_weights=True,
    revision="2fb374d5d4430a1c833808b40816cb72cd5eaa74",
    release_date="2026-12-18",
    n_parameters=1626268672,
    n_embedding_parameters=155312128,
    memory_usage_mb=3102,
    max_tokens=32768,
    embed_dim=[32, 64, 128, 256, 512, 768, 1024],
    license="cc-by-nc-4.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "safetensors",
    ],
    use_instructions=True,
    reference="https://huggingface.co/jinaai/jina-embeddings-v5.1-omni-small",
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="jinaai/jina-embeddings-v5-omni-small",
    citation=_V5_OMNI_CITATION,
    extra_requirements_groups=["peft>=0.11.0"],
)

jina_embeddings_v51_omni_nano = ModelMeta(
    loader=JinaV5OmniWrapper,
    loader_kwargs=_V51_OMNI_LOADER_KWARGS,
    name="jinaai/jina-embeddings-v5.1-omni-nano",
    model_type=["dense"],
    modalities=["text", "image", "audio", "video"],
    languages=multilingual_langs,
    open_weights=True,
    revision="d4ea020f8eaca377ed65d19adb3b97f634bcc48e",
    release_date="2026-12-18",
    n_parameters=985984512,
    n_embedding_parameters=98503680,
    memory_usage_mb=1881,
    max_tokens=8192,
    embed_dim=[32, 64, 128, 256, 512, 768],
    license="cc-by-nc-4.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "safetensors",
    ],
    use_instructions=True,
    reference="https://huggingface.co/jinaai/jina-embeddings-v5.1-omni-nano",
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="jinaai/jina-embeddings-v5-omni-nano",
    citation=_V5_OMNI_CITATION,
    extra_requirements_groups=["peft>=0.11.0"],
)

jina_reranker_v3 = ModelMeta(
    loader=JinaRerankerV3Wrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
    ),
    name="jinaai/jina-reranker-v3",
    model_type=["cross-encoder"],
    languages=multilingual_langs,
    open_weights=True,
    revision="050e171c4f75dfec5b648ed8470a2475e5a30f30",
    release_date="2025-09-18",  # official release date
    modalities=["text"],
    n_parameters=596836352,
    n_embedding_parameters=155582464,
    memory_usage_mb=1138,
    max_tokens=131072,
    embed_dim=None,
    license="cc-by-nc-4.0",
    similarity_fn_name=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=None,
    reference="https://huggingface.co/jinaai/jina-reranker-v3",
    public_training_code=None,
    public_training_data=None,
    training_datasets=JINARerankerV3_TRAINING_DATA,
    adapted_from="Qwen/Qwen3-0.6B",
    citation="""@misc{wang_jina-reranker-v3_2025,
      title={jina-reranker-v3: Last but Not Late Interaction for Listwise Document Reranking},
      author={Feng Wang and Yuqing Li and Han Xiao},
      year={2025},
      eprint={2509.25085},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2509.25085},}
""",
    superseded_by="jinaai/jina-reranker-v3.5",
    extra_requirements_groups=["transformers<5"],
)


jina_reranker_v3_5 = ModelMeta(
    loader=JinaRerankerV3Wrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
    ),
    name="jinaai/jina-reranker-v3.5",
    model_type=["cross-encoder"],
    languages=multilingual_langs,
    open_weights=True,
    revision="cbe7fd34449cc1a036c2959fa3c9b1deca6730ed",
    release_date="2026-07-20",
    modalities=["text"],
    n_parameters=596836352,
    n_embedding_parameters=155582464,
    memory_usage_mb=1138,
    max_tokens=131072,
    embed_dim=None,
    license="cc-by-nc-4.0",
    similarity_fn_name=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    use_instructions=None,
    reference="https://huggingface.co/jinaai/jina-reranker-v3.5",
    public_training_code=None,
    public_training_data=None,
    training_datasets=None,
    adapted_from="jinaai/jina-reranker-v3",
    citation="""@misc{nasika_jina-reranker-v35_2026,
      title={jina-reranker-v3.5: An Efficient Listwise Reranker with Hybrid Attention and Self-Distillation},
      author={Christina Nasika and Feng Wang and Antonis Krasakis and Han Xiao},
      year={2026},
      eprint={2607.18152},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2607.18152},
}""",
)

jina_embeddings_v4 = ModelMeta(
    loader=JinaV4Wrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
        model_prompts={
            "Retrieval-query": "retrieval.query",
            "Retrieval-document": "retrieval.passage",
            "STS": "text-matching",
            "PairClassification": "text-matching",
            "DocumentUnderstanding": "retrieval.query",
        },
    ),
    name="jinaai/jina-embeddings-v4",
    model_type=["dense"],
    languages=XLMR_LANGUAGES,
    open_weights=True,
    revision="4a58ca57710c49f51896e4bc820e202fbf64904b",
    release_date="2025-06-24",  # official release date
    modalities=["image", "text"],
    n_parameters=3934695552,
    n_embedding_parameters=311164928,
    memory_usage_mb=7500,
    max_tokens=32768,
    embed_dim=2048,
    license="cc-by-nc-4.0",
    similarity_fn_name="cosine",
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=True,
    reference="https://huggingface.co/jinaai/jina-embeddings-v4",
    public_training_code=None,
    public_training_data=None,
    training_datasets=JinaV4_TRAINING_DATA,
    adapted_from="Qwen/Qwen2.5-VL-3B-Instruct",
    citation="""@inproceedings{gunther_jina-embeddings-v4_2025,
  address = {Suzhuo, China},
  author = {G{\\"u}nther, Michael and Sturua, Saba and Akram, Mohammad Kalim and Mohr, Isabelle and Ungureanu, Andrei and Wang, Bo and Eslami, Sedigheh and Martens, Scott and Werk, Maximilian and Wang, Nan and Xiao, Han},
  booktitle = {Proceedings of the 5th Workshop on Multilingual Representation Learning ({MRL} 2025)},
  doi = {10.18653/v1/2025.mrl-main.36},
  editor = {Adelani, David Ifeoluwa and Arnett, Catherine and Ataman, Duygu and Chang, Tyler A. and Gonen, Hila and Raja, Rahul and Schmidt, Fabian and Stap, David and Wang, Jiayi},
  isbn = {979-8-89176-345-6},
  month = {nov},
  pages = {531--550},
  publisher = {Association for Computational Linguistics},
  title = {jina-embeddings-v4: Universal Embeddings for Multimodal Multilingual Retrieval},
  url = {https://aclanthology.org/2025.mrl-main.36/},
  year = {2025},
}""",
    # peft>=0.21 leaves the task adapters inactive
    extra_requirements_groups=[
        "peft>=0.15.2,<0.21.0",
        "torchvision>=0.22.1",
        "transformers>=4.52.0,<5.0.0",
    ],
)

jina_embeddings_v3 = ModelMeta(
    loader=JinaWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
        model_prompts={
            "Retrieval-query": "retrieval.query",
            "Retrieval-document": "retrieval.passage",
            "Clustering": "separation",
            "Classification": "classification",
            "STS": "text-matching",
            "PairClassification": "classification",
            "BitextMining": "text-matching",
            "MultilabelClassification": "classification",
            "Reranking": "separation",
            "Summarization": "text-matching",
        },
    ),
    name="jinaai/jina-embeddings-v3",
    model_type=["dense"],
    languages=XLMR_LANGUAGES,
    open_weights=True,
    revision="215a6e121fa0183376388ac6b1ae230326bfeaed",
    release_date="2024-09-18",  # official release date
    n_parameters=572310396,
    n_embedding_parameters=256002048,
    memory_usage_mb=1092,
    max_tokens=8192,
    embed_dim=1024,
    license="cc-by-nc-4.0",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=[
        "Sentence Transformers",
        "PyTorch",
        "Transformers",
        "ONNX",
        "safetensors",
    ],
    use_instructions=True,
    reference="https://huggingface.co/jinaai/jina-embeddings-v3",
    public_training_code=None,
    public_training_data=None,
    training_datasets={
        # CulturaX
        "STS12",
        # "SICK",
        # "WMT19",
        # "MADLAD-3B",
        # NLI
        "MSMARCO",
        "MSMARCOHardNegatives",
        "NanoMSMARCORetrieval",
        "mMARCO-NL",  # translation not trained on
        "NQ",
        "NQHardNegatives",
        "NanoNQRetrieval",
        "NQ-PL",  # translation not trained on
        "NQ-NL",  # translation not trained on
        # oasst1, oasst2
    },
    adapted_from="XLM-RoBERTa",
    citation="""
    @misc{sturua_jina-embeddings-v3_2024,
      title={jina-embeddings-v3: Multilingual Embeddings With Task LoRA},
      author={Saba Sturua and Isabelle Mohr and Mohammad Kalim Akram and Michael Günther and Bo Wang and Markus Krimmel and Feng Wang and Georgios Mastrapas and Andreas Koukounas and Andreas Koukounas and Nan Wang and Han Xiao},
      year={2024},
      eprint={2409.10173},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2409.10173},
    }
    """,
    # sentence-transformers>=5.4 passes cache_dir twice into the remote custom_st.py
    extra_requirements_groups=[
        "einops>=0.8.0",
        "flash-attn>=2.6.3",
        "transformers<5",
        "sentence-transformers>=3.1.0,<5.4.0",
    ],
)

jina_embeddings_v2_base_de = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
    ),
    name="jinaai/jina-embeddings-v2-base-de",
    model_type=["dense"],
    languages=["deu-Latn", "eng-Latn"],
    open_weights=True,
    revision="3f9eede875721714945b6a99a3198299243cf2be",
    release_date="2024-01-12",
    n_parameters=160813824,
    n_embedding_parameters=46_891_008,
    memory_usage_mb=307,
    embed_dim=768,
    license="apache-2.0",
    max_tokens=8192,
    reference="https://huggingface.co/jinaai/jina-embeddings-v2-base-de",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "ONNX", "safetensors"],
    use_instructions=False,
    superseded_by=None,
    adapted_from=None,
    training_datasets=None,
    public_training_code=None,
    public_training_data=None,
    citation="""@misc{mohr_multitask_2024,
      title={Multi-Task Contrastive Learning for 8192-Token Bilingual Text Embeddings},
      author={Isabelle Mohr and Markus Krimmel and Saba Sturua and Mohammad Kalim Akram and Andreas Koukounas and Michael Günther and Georgios Mastrapas and Vinit Ravishankar and Joan Fontanals Martínez and Feng Wang and Qi Liu and Ziniu Yu and Jie Fu and Saahil Ognawala and Susana Guzman and Bo Wang and Maximilian Werk and Nan Wang and Han Xiao},
      year={2024},
      eprint={2402.17016},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}""",
    extra_requirements_groups=["transformers<5"],
)

jina_embeddings_v2_base_en = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
    ),
    name="jinaai/jina-embeddings-v2-base-en",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="6e85f575bc273f1fd840a658067d0157933c83f0",
    release_date="2023-09-27",
    n_parameters=137368320,
    n_embedding_parameters=23_445_504,
    memory_usage_mb=262,
    embed_dim=768,
    license="apache-2.0",
    max_tokens=8192,
    reference="https://huggingface.co/jinaai/jina-embeddings-v2-base-en",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "ONNX", "safetensors"],
    use_instructions=False,
    superseded_by=None,
    adapted_from="jina-bert-base-en-v1",  # pretrained on C4 with Alibi to support longer context.
    training_datasets={
        "PAQ",
        "GooAQ",
        "WikiAnswers",
        "AmazonQA",
        "ELI5",
        "SentenceCompression",
        "SimpleWikipedia",
        "Specter",
        "Squad2",
        "Tmdb",
        "TrivialQA",
        "TweetQA",
        "WikiHow",
        "XMarket",  # adopted from Cross-Market Recommendation (XMRec).
        "S2ORC",  # title abstract pair.
        "YahooAnswers",  # question answer pair.
        "MSMARCO",  # pairs and mined hard negative.
        "StackExchange",  # title body pair.
        "QuoraQA",  # duplicate question pairs.
        "MsCocoCaptions",  # pairs describe the same image.
        "Flickr30k",  # pairs describe the same image.
        "SNLI",  # random negative.
        "ESCI",  # exact match as positive match and mined hard negative.
        "NegationDataset",  # synthetically generated negation dataset https://huggingface.co/datasets/jinaai/negation-dataset
        "NQ",  # mined hard negative.
        "HotpotQA",  # mined hard negative.
        "FEVER",  # mined hard negative.
        "CC-NEWS",  # title-content with random negative.
    },
    public_training_code=None,
    public_training_data=None,
    citation="""@misc{gunther_jina_2023,
      title={Jina Embeddings 2: 8192-Token General-Purpose Text Embeddings for Long Documents},
      author={Michael Günther and Jackmin Ong and Isabelle Mohr and Alaeddine Abdessalem and Tanguy Abel and Mohammad Kalim Akram and Susana Guzman and Georgios Mastrapas and Saba Sturua and Bo Wang and Maximilian Werk and Nan Wang and Han Xiao},
      year={2023},
      eprint={2310.19923},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}""",
    extra_requirements_groups=["transformers<5"],
)

jina_embeddings_v2_small_en = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
    ),
    name="jinaai/jina-embeddings-v2-small-en",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="44e7d1d6caec8c883c2d4b207588504d519788d0",
    release_date="2023-09-27",
    n_parameters=32690688,
    n_embedding_parameters=15_630_336,
    memory_usage_mb=62,
    embed_dim=512,
    license="apache-2.0",
    max_tokens=8192,
    reference="https://huggingface.co/jinaai/jina-embeddings-v2-small-en",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "ONNX", "safetensors"],
    use_instructions=False,
    superseded_by=None,
    adapted_from="jina-bert-smalll-en-v1",  # pretrained on C4 with Alibi to support longer context
    training_datasets={
        "PAQ",
        "GooAQ",
        "WikiAnswers",
        "AmazonQA",
        "ELI5",
        "SentenceCompression",
        "SimpleWikipedia",
        "Specter",
        "Squad2",
        "Tmdb",
        "TrivialQA",
        "TweetQA",
        "WikiHow",
        "XMarket",  # adopted from Cross-Market Recommendation (XMRec).
        "S2ORC",  # title abstract pair.
        "YahooAnswers",  # question answer pair.
        "MSMARCO",  # pairs and mined hard negative.
        "StackExchange",  # title body pair.
        "QuoraQA",  # duplicate question pairs.
        "MsCocoCaptions",  # pairs describe the same image.
        "Flickr30k",  # pairs describe the same image.
        "SNLI",  # random negative.
        "ESCI",  # exact match as positive match and mined hard negative.
        "NegationDataset",  # synthetically generated negation dataset https://huggingface.co/datasets/jinaai/negation-dataset
        "NQ",  # mined hard negative.
        "HotpotQA",  # mined hard negative.
        "FEVER",  # mined hard negative.
        "CC-NEWS",  # title content with random negative.
    },
    public_training_code=None,
    public_training_data=None,
    citation="""@misc{gunther_jina_2023,
      title={Jina Embeddings 2: 8192-Token General-Purpose Text Embeddings for Long Documents},
      author={Michael Günther and Jackmin Ong and Isabelle Mohr and Alaeddine Abdessalem and Tanguy Abel and Mohammad Kalim Akram and Susana Guzman and Georgios Mastrapas and Saba Sturua and Bo Wang and Maximilian Werk and Nan Wang and Han Xiao},
      year={2023},
      eprint={2310.19923},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}""",
    extra_requirements_groups=["transformers<5"],
)

jina_embedding_b_en_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="jinaai/jina-embedding-b-en-v1",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="32aa658e5ceb90793454d22a57d8e3a14e699516",
    release_date="2023-07-07",
    n_parameters=109628544,
    n_embedding_parameters=24_674_304,
    memory_usage_mb=420,
    embed_dim=768,
    license="apache-2.0",
    max_tokens=512,
    reference="https://huggingface.co/jinaai/jina-embedding-b-en-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch"],
    use_instructions=False,
    superseded_by="jinaai/jina-embeddings-v2-base-en",
    adapted_from="google-t5/t5-base",
    training_datasets={
        "PAQ",
        "GooAQ",
        "WikiAnswers",
        "AmazonQA",
        "ELI5",
        "SentenceCompression",
        "SimpleWikipedia",
        "Specter",
        "Squad2",
        "Tmdb",
        "TrivialQA",
        "TweetQA",
        "WikiHow",
        "XMarket",  # adopted from Cross-Market Recommendation (XMRec).
        "S2ORC",  # title abstract pair.
        "YahooAnswers",  # question answer pair.
        "MSMARCO",  # pairs and mined hard negative.
        "StackExchange",  # title body pair.
        "QuoraQA",  # duplicate question pairs.
        "MsCocoCaptions",  # pairs describe the same image.
        "Flickr30k",  # pairs describe the same image.
        "SNLI",  # random negative.
        "ESCI",  # exact match as positive match and mined hard negative.
        "NegationDataset",  # synthetically generated negation dataset https://huggingface.co/datasets/jinaai/negation-dataset
    },
    public_training_code=None,
    public_training_data=None,
    citation="""@inproceedings{gunther_jina_2023a,
  address = {Singapore},
  author = {G{\\"u}nther, Michael and Milliken, Louis and Geuter, Jonathan and Mastrapas, Georgios and Wang, Bo and Xiao, Han},
  booktitle = {Proceedings of the 3rd Workshop for Natural Language Processing Open Source Software ({NLP}-{OSS} 2023)},
  doi = {10.18653/v1/2023.nlposs-1.2},
  editor = {Tan, Liling and Milajevs, Dmitrijs and Chauhan, Geeticka and Gwinnup, Jeremy and Rippeth, Elijah},
  month = {dec},
  pages = {8--18},
  publisher = {Association for Computational Linguistics},
  title = {{J}ina Embeddings: A Novel Set of High-Performance Sentence Embedding Models},
  url = {https://aclanthology.org/2023.nlposs-1.2/},
  year = {2023},
}""",
)

jina_embedding_s_en_v1 = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="jinaai/jina-embedding-s-en-v1",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="5ac6cd473e2324c6d5f9e558a6a9f65abb57143e",
    release_date="2023-07-07",
    n_parameters=35330816,
    n_embedding_parameters=16_449_536,
    memory_usage_mb=134,
    embed_dim=512,
    license="apache-2.0",
    max_tokens=512,
    reference="https://huggingface.co/jinaai/jina-embedding-s-en-v1",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch"],
    use_instructions=False,
    superseded_by="jinaai/jina-embeddings-v2-small-en",
    adapted_from="google-t5/t5-small",
    training_datasets={
        "PAQ",
        "GooAQ",
        "WikiAnswers",
        "AmazonQA",
        "ELI5",
        "SentenceCompression",
        "SimpleWikipedia",
        "Specter",
        "Squad2",
        "Tmdb",
        "TrivialQA",
        "TweetQA",
        "WikiHow",
        "XMarket",  # adopted from Cross-Market Recommendation (XMRec).
        "S2ORC",  # title abstract pair.
        "YahooAnswers",  # question answer pair.
        "MSMARCO",  # pairs and mined hard negative.
        "StackExchange",  # title body pair.
        "QuoraQA",  # duplicate question pairs.
        "MsCocoCaptions",  # pairs describe the same image.
        "Flickr30k",  # pairs describe the same image.
        "SNLI",  # random negative.
        "ESCI",  # exact match as positive match and mined hard negative.
        "NegationDataset",  # synthetically generated negation dataset https://huggingface.co/datasets/jinaai/negation-dataset
    },
    public_training_code=None,
    public_training_data=None,
    citation="""@inproceedings{gunther_jina_2023a,
  address = {Singapore},
  author = {G{\\"u}nther, Michael and Milliken, Louis and Geuter, Jonathan and Mastrapas, Georgios and Wang, Bo and Xiao, Han},
  booktitle = {Proceedings of the 3rd Workshop for Natural Language Processing Open Source Software ({NLP}-{OSS} 2023)},
  doi = {10.18653/v1/2023.nlposs-1.2},
  editor = {Tan, Liling and Milajevs, Dmitrijs and Chauhan, Geeticka and Gwinnup, Jeremy and Rippeth, Elijah},
  month = {dec},
  pages = {8--18},
  publisher = {Association for Computational Linguistics},
  title = {{J}ina Embeddings: A Novel Set of High-Performance Sentence Embedding Models},
  url = {https://aclanthology.org/2023.nlposs-1.2/},
  year = {2023},
}""",
)
