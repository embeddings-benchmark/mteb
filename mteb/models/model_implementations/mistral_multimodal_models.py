"""Mistral Multimodal Embed ("Clipstral"): a dual encoder for text, images and videos.

Loaded through Sentence Transformers, as in the model card. The model takes no prompts
(config_sentence_transformers.json has empty `prompts`).
"""

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

_CLIPSTRAL_CITATION = """
@misc{tomasini_clipstral_2026,
  archiveprefix = {arXiv},
  author = {Tomasini, Umberto and Baldassarre, Federico and Menneer, Rupert and Futeral, Matthieu and Somerville Roberts, Josselin and Andr{\\'e}, Matthieu and Thimonier, Hugo and Cha, Sean and Tep, Kilian and Gottlob, Emmanuel and Hodan, Tomas and Vaze, Sagar and others},
  eprint = {2611.40240},
  primaryclass = {cs.CV},
  title = {Clipstral: Image, Video, and Multilingual Text Embedder},
  url = {https://arxiv.org/abs/2611.40240},
  year = {2026},
}
"""

mistral_multimodal_embed_1b = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    loader_kwargs=dict(
        trust_remote_code=True,
        # bfloat16, as the model card uses on GPU (README.md:170)
        model_kwargs={"dtype": "bfloat16"},
        # 16 frames per clip, as in training and evaluation (paper, Sec. 3.2.2 and 4.1)
        num_frames=16,
    ),
    name="mistralai/Mistral-Multimodal-Embed-1B",
    revision="bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff",
    release_date="2026-11-30",
    # The card and paper say "multilingual" without listing the training languages.
    # These are the 36 languages of XM3600, on which the authors report retrieval
    # scores (paper, Tab. 7).
    languages=[
        "ara-Arab",
        "ben-Beng",
        "ces-Latn",
        "dan-Latn",
        "deu-Latn",
        "ell-Grek",
        "eng-Latn",
        "fas-Arab",
        "fil-Latn",
        "fin-Latn",
        "fra-Latn",
        "heb-Hebr",
        "hin-Deva",
        "hrv-Latn",
        "hun-Latn",
        "ind-Latn",
        "ita-Latn",
        "jpn-Jpan",
        "kor-Hang",
        "mri-Latn",
        "nld-Latn",
        "nor-Latn",
        "pol-Latn",
        "por-Latn",
        "quz-Latn",
        "ron-Latn",
        "rus-Cyrl",
        "spa-Latn",
        "swa-Latn",
        "swe-Latn",
        "tel-Telu",
        "tha-Thai",
        "tur-Latn",
        "ukr-Cyrl",
        "vie-Latn",
        "zho-Hans",
    ],
    modalities=["text", "image", "video"],
    model_type=["dense"],
    # safetensors metadata of the model repository
    n_parameters=1_241_620_225,
    # text_vocab_size (131072) * text_dim (1792), config.json
    n_embedding_parameters=234_881_024,
    memory_usage_mb=2368,
    embed_dim=1024,
    # No fixed context limit: rotary positions, and the authors do not truncate
    max_tokens=None,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "Sentence Transformers", "safetensors"],
    reference="https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    # About 7.6B image-text pairs and 57M video clips "from different sources"
    # (paper, Sec. 3.2); the datasets are not named.
    training_datasets=None,
    citation=_CLIPSTRAL_CITATION,
    extra_requirements_groups=["image", "video", "multimodal-sbert"],
)
