"""Mistral Multimodal Embed ("Clipstral"): a dual encoder for text, images and videos.

Loaded through Sentence Transformers, as in the model card. The model takes no prompts
(config_sentence_transformers.json has empty `prompts`).
"""

from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.required_dependencies import REQUIRED_DEPENDENCIES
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
        model_kwargs={"dtype": "bfloat16"},
        num_frames=16,
    ),
    name="mistralai/Mistral-Multimodal-Embed-1B",
    revision="bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff",
    release_date="2026-11-30",
    # No training languages are listed; these are the 36 XM3600 languages evaluated in the paper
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
    n_parameters=1_241_620_225,
    n_embedding_parameters=234_881_024,
    memory_usage_mb=2368,
    embed_dim=1024,
    # No context limit: the configs set no maximum length, the text tower uses RoPE with no
    # position cap, and the paper reports no truncation for the model (Tab. 15)
    max_tokens=None,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "Sentence Transformers", "safetensors"],
    reference="https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=False,
    training_datasets=None,
    citation=_CLIPSTRAL_CITATION,
    extra_requirements_groups=["image", "video", "opencv"],
    required_dependencies=REQUIRED_DEPENDENCIES["multimodal-sbert"],
)
