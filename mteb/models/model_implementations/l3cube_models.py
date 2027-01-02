from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper

# IndicXNLI training pairs (https://arxiv.org/abs/2304.11434, section 3.3)
L3CUBE_NLI_TRAINING_DATA = {"IndicXnliPairClassification"}
# + the STSb train split, machine-translated into the target languages (same paper, section 3.1)
L3CUBE_STS_TRAINING_DATA = L3CUBE_NLI_TRAINING_DATA | {"STSBenchmark"}

INDIC_SBERT_LANGUAGES = [
    "hin-Deva",
    "mar-Deva",
    "kan-Knda",
    "tel-Telu",
    "mal-Mlym",
    "tam-Taml",
    "guj-Gujr",
    "ory-Orya",
    "ben-Beng",
    "pan-Guru",
    "eng-Latn",
]

INDIC_SBERT_CITATION = """@article{deode_l3cube-indicsbert_2023,
  author = {Deode, Samruddhi and Gadre, Janhavi and Kajale, Aditi and Joshi, Ananya and Joshi, Raviraj},
  journal = {arXiv preprint arXiv:2304.11434},
  title = {L3Cube-IndicSBERT: A simple approach for learning cross-lingual sentence representations using multilingual BERT},
  year = {2023},
}"""

HIND_SBERT_CITATION = """@inbook{joshi_l3cube-mahasbert_2022,
  author = {Joshi, Ananya and Kajale, Aditi and Gadre, Janhavi and Deode, Samruddhi and Joshi, Raviraj},
  booktitle = {Intelligent Computing},
  doi = {10.1007/978-3-031-37963-5_82},
  isbn = {9783031379635},
  issn = {2367-3389},
  pages = {1184–1199},
  publisher = {Springer Nature Switzerland},
  title = {L3Cube-MahaSBERT and HindSBERT: Sentence BERT Models and Benchmarking BERT Sentence Representations for Hindi and Marathi},
  url = {https://doi.org/10.1007/978-3-031-37963-5_82},
  year = {2023},
}"""

indic_sentence_bert_nli = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="l3cube-pune/indic-sentence-bert-nli",
    model_type=["dense"],
    languages=INDIC_SBERT_LANGUAGES,
    open_weights=True,
    revision="aab1d6a0ace569c670f54173e1b0f0bb607f13c8",
    release_date="2023-03-04",
    n_parameters=237_556_736,
    n_embedding_parameters=151_514_880,
    memory_usage_mb=906,
    embed_dim=768,
    license="cc-by-4.0",
    max_tokens=512,
    reference="https://huggingface.co/l3cube-pune/indic-sentence-bert-nli",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    training_datasets=L3CUBE_NLI_TRAINING_DATA,
    adapted_from="google/muril-base-cased",
    citation=INDIC_SBERT_CITATION,
)

indic_sentence_similarity_sbert = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="l3cube-pune/indic-sentence-similarity-sbert",
    model_type=["dense"],
    languages=INDIC_SBERT_LANGUAGES,
    open_weights=True,
    revision="b07ef91a96390f3e35ce94ddb42340861519bf07",
    release_date="2023-03-04",
    n_parameters=237_556_736,
    n_embedding_parameters=151_514_880,
    memory_usage_mb=906,
    embed_dim=768,
    license="cc-by-4.0",
    max_tokens=512,
    reference="https://huggingface.co/l3cube-pune/indic-sentence-similarity-sbert",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    training_datasets=L3CUBE_STS_TRAINING_DATA,
    adapted_from="l3cube-pune/indic-sentence-bert-nli",
    citation=INDIC_SBERT_CITATION,
)

hindi_sentence_similarity_sbert = ModelMeta(
    loader=SentenceTransformerEncoderWrapper,
    name="l3cube-pune/hindi-sentence-similarity-sbert",
    model_type=["dense"],
    languages=["hin-Deva"],
    open_weights=True,
    revision="1ac1c75727339338dfd67de7346eb2fda0798267",
    release_date="2022-11-05",
    n_parameters=237_556_736,
    n_embedding_parameters=151_514_880,
    memory_usage_mb=906,
    embed_dim=768,
    license="cc-by-4.0",
    max_tokens=512,
    reference="https://huggingface.co/l3cube-pune/hindi-sentence-similarity-sbert",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers", "safetensors"],
    use_instructions=False,
    public_training_code=None,
    public_training_data=None,
    training_datasets=L3CUBE_STS_TRAINING_DATA,
    adapted_from="l3cube-pune/hindi-sentence-bert-nli",
    citation=HIND_SBERT_CITATION,
)
