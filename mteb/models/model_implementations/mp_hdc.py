"""MTEB wrapper for the pinned MP-HDC P1/P2 inference profile."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from tqdm.auto import tqdm

from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.types import OutputDType, PromptType

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from torch.utils.data import DataLoader

    from mteb import TaskMetadata
    from mteb.types import Array, BatchedInput, EncodeKwargs


MODEL_NAME = "nilmeruo/MP-HDC"
MODEL_REVISION = "5604c71bf79e6ba5eee951bb0b3f9f1c3e593356"
ACTIVE_WEIGHTS = (1, 2, 0, 0, 0)
CELLS = 1024
EMBED_DIM = 2 * CELLS


class P1P2Encoder(AbsEncoder):
    """Encode MTEB text batches with the public P1/P2-only artifact."""

    def __init__(
        self,
        model_name: str,
        revision: str,
        device: str | None = None,
        batch_size: int = 512,
    ) -> None:
        """Load the pinned model; only ``device=None`` or ``"cpu"`` is supported."""
        if model_name != MODEL_NAME:
            raise ValueError(f"Only {MODEL_NAME!r} is supported")
        if revision != MODEL_REVISION:
            raise ValueError(f"Only revision {MODEL_REVISION!r} is supported")
        if device not in (None, "cpu"):
            raise ValueError("MP-HDC's published inference runtime supports CPU only")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        from huggingface_hub import hf_hub_download
        from mp_hdc_inference import HDCEncoder

        artifact = hf_hub_download(
            repo_id=model_name,
            filename="mp_hdc_v45.npz",
            revision=revision,
        )
        self.encoder = HDCEncoder.load(artifact, weights=ACTIVE_WEIGHTS)
        self.batch_size = batch_size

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
        """Encode text batches; supports ``batch_size``, ``show_progress_bar``, and ``precision``."""
        del task_metadata, hf_split, hf_subset
        batch_size = kwargs.get("batch_size", self.batch_size)
        show_progress_bar = kwargs.get("show_progress_bar", True)
        precision = kwargs.get("precision")
        if precision not in (None, "float32"):
            raise ValueError("Only float32 output is supported")
        batch_size = self.batch_size if batch_size is None else batch_size
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        role = "query" if prompt_type == PromptType.query else "document"
        batches: list[np.ndarray] = []
        for batch in tqdm(inputs, disable=not show_progress_bar):
            texts = batch["text"]
            vectors = self.encoder.encode(
                texts,
                role=role,
                batch_size=batch_size,
                weights=ACTIVE_WEIGHTS,
            )
            # HDCEncoder repeats P2 twice to preserve weighted Hamming geometry.
            # Folding those identical coordinates gives a 2,048-D vector with
            # exactly the same cosine scores and the native code remains 256 B.
            compact = np.empty((len(vectors), EMBED_DIM), dtype=np.float32)
            compact[:, :CELLS] = vectors[:, :CELLS]
            compact[:, CELLS:] = vectors[:, CELLS : 2 * CELLS] * np.sqrt(
                np.float32(2.0)
            )
            batches.append(compact)
        if not batches:
            return np.empty((0, EMBED_DIM), dtype=np.float32)
        return np.concatenate(batches, axis=0)


mp_hdc_p1p2 = ModelMeta(
    loader=P1P2Encoder,
    name=MODEL_NAME,
    revision=MODEL_REVISION,
    release_date="2026-12-02",
    languages=["eng-Latn"],
    n_parameters=15_023_616,
    n_embedding_parameters=13_228_544,
    memory_usage_mb=60,
    embed_dim=EMBED_DIM,
    max_tokens=192,
    license="cc-by-nc-nd-4.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    reference=f"https://huggingface.co/{MODEL_NAME}",
    citation=None,
    similarity_fn_name="cosine",
    framework=["NumPy"],
    use_instructions=False,
    training_datasets={
        "AllNLI",
        "AmazonQA",
        "BLESS",
        "Counter-Fitting",
        "EVALution",
        "FinQARetrieval",
        "GooAQ",
        "HotpotQA",
        "K&H+N",
        "MSMARCO",
        "MedMCQA",
        "NQ",
        "PAWS",
        "QASPER",
        "S2ORC",
        "SPECTER",
        "SQuAD",
        "STSBenchmark",
        "SciRepEval (search, cite_prediction_new)",
        "StackExchange",
        "StackExchangeDupQuestions",
        "TAT-QA",
        "WikiAnswers",
        "YahooQA",
    },
    output_dtypes=[OutputDType.FLOAT32],
    extra_requirements_groups=["mp-hdc"],
)

