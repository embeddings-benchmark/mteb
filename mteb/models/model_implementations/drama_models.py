"""DRAMA: dense retrievers built on a pruned Llama 3.2 backbone (https://arxiv.org/abs/2502.18460)."""

from __future__ import annotations

from typing import Any

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from mteb.types import PromptType

from .e5_instruct import E5_MISTRAL_TRAINING_DATA

DRAMA_CITATION = """@article{ma_drama_2025,
  title={DRAMA: Diverse Augmentation from Large Language Models to Smaller Dense Retrievers},
  author={Ma, Xueguang and Lin, Xi Victoria and Oguz, Barlas and Lin, Jimmy and Yih, Wen-tau and Chen, Xilun},
  journal={arXiv preprint arXiv:2502.18460},
  year={2025}
}"""

# Languages covered by pruning and retriever training (model card and paper appendix A.4).
DRAMA_LANGUAGES = [
    "ara-Arab",
    "ben-Beng",
    "deu-Latn",
    "eng-Latn",
    "fas-Arab",
    "fin-Latn",
    "fra-Latn",
    "hin-Deva",
    "ind-Latn",
    "ita-Latn",
    "jpn-Jpan",
    "kor-Hang",
    "por-Latn",
    "rus-Cyrl",
    "spa-Latn",
    "swa-Latn",
    "tel-Telu",
    "tha-Thai",
    "yor-Latn",
    "zho-Hans",
]

# Section 4.1 and 4.4: the retrievers are fine-tuned on LLM-augmented web and Wikipedia data mixed with the
# public E5-Mistral fine-tuning data (as replicated for bge-en-icl, https://arxiv.org/abs/2409.15700): ELI5,
# HotpotQA, FEVER, MIRACL, MS MARCO passage and document, NQ, NLI, SQuAD, TriviaQA, Quora duplicates, Mr. TyDi,
# DuReader and T2Ranking. The teacher retrievers that label the augmented data were also trained on MS MARCO and
# MIRACL. ELI5, NLI and TriviaQA have no MTEB counterpart.
DRAMA_TRAINING_DATA = E5_MISTRAL_TRAINING_DATA | {
    "NanoHotpotQARetrieval",
    "NanoFEVERRetrieval",
    "NanoQuoraRetrieval",
    "QuoraRetrieval",
    "QuoraRetrievalHardNegatives",
    "DuRetrieval",
    "T2Retrieval",
    "T2Reranking",
}

DRAMA_PROMPTS = {
    PromptType.query.value: "Query: ",
    PromptType.document.value: "",
}


def _check_bidirectional_mask_support() -> None:
    """Fail loudly on transformers releases where DRAMA would silently run with causal attention.

    The remote `DramaModel` makes Llama bidirectional by overriding `LlamaModel._update_causal_mask`. Newer
    transformers releases build the mask with `masking_utils.create_causal_mask` instead and never call that
    override; only releases whose `create_causal_mask` honours `config.is_causal` can be made bidirectional
    without patching the model code.
    """
    import inspect

    from transformers import LlamaModel

    if hasattr(LlamaModel, "_update_causal_mask"):
        return  # older transformers: the remote `_update_causal_mask` override is used
    from transformers import masking_utils

    if "is_causal" not in inspect.getsource(masking_utils.create_causal_mask):
        import transformers

        raise RuntimeError(
            f"transformers {transformers.__version__} builds a causal attention mask for DRAMA that cannot be "
            "switched off, which changes its embeddings. Use a release whose `create_causal_mask` honours "
            "`config.is_causal` (5.17 and later do) or an older one whose `LlamaModel` still calls "
            "`_update_causal_mask`."
        )


class DramaWrapper(SentenceTransformerEncoderWrapper):
    """DRAMA through sentence-transformers, with the bidirectional attention the checkpoints were trained with.

    With recent transformers the stock sentence-transformers load gives causal attention on every padded batch
    (the model card similarities are off by up to 0.17 for drama-1b), because the remote `_update_causal_mask`
    override is no longer called. Setting `config.is_causal=False` makes `create_causal_mask` return a
    padding-only mask, which restores the model card outputs exactly.
    """

    def __init__(
        self,
        model: str,
        revision: str | None = None,
        device: str | None = None,
        model_prompts: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        _check_bidirectional_mask_support()
        kwargs.setdefault("trust_remote_code", True)
        super().__init__(
            model,
            revision=revision,
            device=device,
            model_prompts=model_prompts,
            **kwargs,
        )
        backbone = self.model[0].auto_model
        backbone.config.is_causal = False
        for layer in backbone.layers:
            layer.self_attn.is_causal = False


_DRAMA_COMMON = dict(
    loader=DramaWrapper,
    model_type=["dense"],
    languages=DRAMA_LANGUAGES,
    open_weights=True,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    license="cc-by-nc-4.0",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    adapted_from="meta-llama/Llama-3.2-1B",
    superseded_by=None,
    public_training_code="https://github.com/facebookresearch/dpr-scale/tree/main/drama",
    public_training_data=None,
    training_datasets=DRAMA_TRAINING_DATA,
    citation=DRAMA_CITATION,
)

drama_base = ModelMeta(
    name="facebook/drama-base",
    # The repo's `AutoModel` entry is a factory (`DramaModelWrapper`) that recent transformers cannot load; it
    # always returns the non-nested `DramaModel` (it checks for Python >= 3.15), so load that class directly.
    loader_kwargs=dict(
        model_prompts=DRAMA_PROMPTS,
        config_kwargs={
            "auto_map": {"AutoModel": "modeling_drama_non_nested.DramaModel"}
        },
    ),
    revision="7ef3558878de60517678f955e6e290c138650fe8",
    release_date="2025-02-24",
    n_parameters=211_766_016,
    n_embedding_parameters=98_500_608,
    memory_usage_mb=808,
    max_tokens=8192,
    embed_dim=768,
    reference="https://huggingface.co/facebook/drama-base",
    **_DRAMA_COMMON,
)

drama_large = ModelMeta(
    name="facebook/drama-large",
    loader_kwargs=dict(model_prompts=DRAMA_PROMPTS),
    revision="a4c3f6950b00a625740f517ee820977b89abfa84",
    release_date="2025-02-25",
    n_parameters=399_803_392,
    n_embedding_parameters=131_334_144,
    memory_usage_mb=1525,
    max_tokens=8192,
    embed_dim=1024,
    reference="https://huggingface.co/facebook/drama-large",
    **_DRAMA_COMMON,
)

drama_1b = ModelMeta(
    name="facebook/drama-1b",
    loader_kwargs=dict(model_prompts=DRAMA_PROMPTS),
    revision="918eb7186281b467e8da9b0a30af72bda6847c02",
    release_date="2025-02-25",
    n_parameters=1_235_814_400,
    n_embedding_parameters=262_668_288,
    memory_usage_mb=4714,
    max_tokens=128_000,
    embed_dim=2048,
    reference="https://huggingface.co/facebook/drama-1b",
    **_DRAMA_COMMON,
)
