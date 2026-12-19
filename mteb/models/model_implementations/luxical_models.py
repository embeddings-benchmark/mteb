from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

from .arctic_models import arctic_embed_m_v2_0
from .denseon_models import lightonai__mdenseon
from .google_embeddinggemma import embedding_gemma_300m
from .harrier_models import Harrier_OSS_v1_0B6
from .qwen3_models import Qwen3_Embedding_0B6

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType

LUXICAL_ONE_CITATION = """@misc{merrick_luxical_2025,
  archiveprefix = {arXiv},
  author = {DatologyAI and Luke Merrick and Alex Fang and Aldo Carranza and Alvin Deng and Amro Abbas and Brett Larsen and Cody Blakeney and Darren Teh and David Schwab and Fan Pan and Haakon Mongstad and Haoli Yin and Jack Urbanek and Jason Lee and Jason Telanoff and Josh Wills and Kaleigh Mentzer and Parth Doshi and Paul Burstein and Pratyush Maini and Ricardo Monti and Rishabh Adiga and Scott Loftin and Siddharth Joshi and Spandan Das and Tony Jiang and Vineeth Dorna and Zhengping Wang and Bogdan Gaza and Ari Morcos and Matthew Leavitt},
  eprint = {2512.09015},
  primaryclass = {cs.CL},
  title = {Luxical: High-Speed Lexical-Dense Text Embeddings},
  url = {https://arxiv.org/abs/2512.09015},
  year = {2025},
}"""


class LuxicalOneModel(AbsEncoder):
    """Wrapper for DatologyAI/luxical-one via its remote `transformers` code.

    The repo's Sentence Transformers module (`luxical_st_wrapper.py`) imports
    `luxical.embedder`, which was removed in `luxical` 2.0, while its
    `luxical_hf_wrapper.py` supports both 1.x and 2.x. Loading through
    `AutoModel` lets this model share the `luxical>=2` extra with luxical-two.
    """

    def __init__(self, model_name: str, revision: str, **kwargs: Any) -> None:
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(
            model_name, revision=revision, trust_remote_code=True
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
        embeddings = [self.model(batch["text"]).embeddings.numpy() for batch in inputs]
        return np.concatenate(embeddings)


luxical_one = ModelMeta(
    loader=LuxicalOneModel,
    name="DatologyAI/luxical-one",
    model_type=["dense"],
    revision="124f3e15b59e58419efe3889d82e0b70f3821e83",
    release_date="2025-11-22",  # first commit of the HF repo
    languages=["eng-Latn"],
    # 192M n-gram embedding weights (96 x 2M) + 10.3M MLP weights
    # (96 -> 3072 -> 3072 -> 192), the float layers in model.safetensors.
    # Integer n-gram lookup tables and the fixed IDF vector are not counted.
    n_parameters=202_321_920,
    n_embedding_parameters=192_000_000,
    memory_usage_mb=887,  # model.safetensors is 929,754,793 bytes
    # Bag of n-grams over the whole document, no truncation (blog post).
    max_tokens=float("inf"),
    embed_dim=192,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/datologyai/luxical/tree/main/projects/luxical_one",
    # Distilled on 50M English FineWeb documents (paper Section 4.1), the
    # sample itself is not released.
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/DatologyAI/luxical-one",
    similarity_fn_name=ScoringFunction.COSINE,  # outputs are L2 normalized
    use_instructions=False,
    # Distilled from Snowflake/snowflake-arctic-embed-m-v2.0 (paper Section 4.1),
    # so the teacher's training data is included. FineWeb is not an mteb dataset.
    training_datasets=arctic_embed_m_v2_0.training_datasets,
    adapted_from=None,  # trained from scratch by distillation, not a fine-tune
    citation=LUXICAL_ONE_CITATION,
    extra_requirements_groups=["luxical>=2.0.0; python_version < '3.15'"],
)
LUXICAL_TWO_CITATION = """@misc{datologyai_luxical-two_2026,
  archiveprefix = {arXiv},
  author = {{DatologyAI Team} and Luke Merrick and Troy Dutton and Anshuman Suri},
  eprint = {2612.17639},
  primaryclass = {cs.CL},
  title = {Luxical 2.0: Upgraded Lexical-Dense Embeddings},
  url = {https://arxiv.org/abs/2612.17639},
  year = {2026},
}"""

# Luxical-Two is distilled from an ensemble of four teachers (paper Section 3.4):
# google/embeddinggemma-300m, microsoft/harrier-oss-v1-0.6b, lightonai/mDenseOn
# and Qwen/Qwen3-Embedding-0.6B, so the teachers' training data is included.
# The 500M-document distillation corpus itself (English web prose, code,
# technical text, multilingual web prose; paper Table 1) is not released and
# its sources are not named, so it adds no mteb datasets.
luxical_two_training_data = (
    (embedding_gemma_300m.training_datasets or set())
    | (Harrier_OSS_v1_0B6.training_datasets or set())
    | (lightonai__mdenseon.training_datasets or set())
    | (Qwen3_Embedding_0B6.training_datasets or set())
)

luxical_two = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs={"trust_remote_code": True},
    name="DatologyAI/luxical-two",
    revision="d2bb35c22ca70ede409fdfbecd8df2d9598f080c",
    release_date="2026-11-23",
    # Languages tagged on the model card. The card also tags code, but lists
    # no programming languages.
    languages=[
        "eng-Latn",
        "arb-Arab",
        "zho-Hans",
        "deu-Latn",
        "fra-Latn",
        "hin-Deva",
        "jpn-Jpan",
        "por-Latn",
        "rus-Cyrl",
        "spa-Latn",
    ],
    # 485.0M n-gram embedding table weights + 9.1M MLP weights (paper Table 1,
    # matches the float tensors in model.safetensors). Integer n-gram lookup
    # tables and the fixed IDF vector are not counted.
    n_parameters=494_068_736,
    n_embedding_parameters=484_992_000,
    memory_usage_mb=1988,  # model.safetensors is 2,084,276,960 bytes (fp32)
    # Bag of n-grams over the whole document, no truncation (paper Section 1).
    max_tokens=float("inf"),
    embed_dim=256,
    license="apache-2.0",
    open_weights=True,
    public_training_code="https://github.com/datologyai/luxical",
    public_training_data=None,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/DatologyAI/luxical-two",
    similarity_fn_name=ScoringFunction.COSINE,  # outputs are L2 normalized
    use_instructions=False,
    training_datasets=luxical_two_training_data,
    adapted_from=None,  # trained from scratch by distillation, not a fine-tune
    citation=LUXICAL_TWO_CITATION,
    extra_requirements_groups=["luxical>=2.0.0; python_version < '3.15'"],
)
