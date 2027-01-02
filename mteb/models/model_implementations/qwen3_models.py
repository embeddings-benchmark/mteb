from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta
from mteb.types import PromptType

if TYPE_CHECKING:
    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.models.models_protocols import EncoderProtocol


def instruction_template(
    instruction: str, prompt_type: PromptType | None = None
) -> str:
    if not instruction or prompt_type == PromptType.document:
        return ""
    if isinstance(instruction, dict):
        if prompt_type is None:
            instruction = next(iter(instruction.values()))  # TODO
        else:
            instruction = instruction[prompt_type]
    return f"Instruct: {instruction}\nQuery:"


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

QWEN3_CITATION = """@article{zhang_qwen3_2025,
  title={Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models},
  author={Zhang, Yanzhao and Li, Mingxin and Long, Dingkun and Zhang, Xin and Lin, Huan and Yang, Baosong and Xie, Pengjun and Yang, An and Liu, Dayiheng and Lin, Junyang and Huang, Fei and Zhou, Jingren},
  journal={arXiv preprint arXiv:2506.05176},
  year={2025}
}"""

training_data = {
    "T2Retrieval",
    "DuRetrieval",
    "MMarcoReranking",
    "CMedQAv2-reranking",
    "NQ",
    "MSMARCO",
    "HotpotQA",
    "FEVER",
    "MrTidyRetrieval",
    "MIRACLRetrieval",
    "CodeSearchNet",
}


def q3e_instruct_loader(
    model_name_or_path: str,
    revision: str,
    *,
    wrapper: type[InstructSentenceTransformerModel] = InstructSentenceTransformerModel,
    apply_instruction_to_passages: bool = False,
    **kwargs: Any,
) -> EncoderProtocol:
    model = wrapper(
        model_name_or_path,
        revision=revision,
        instruction_template=instruction_template,
        apply_instruction_to_passages=apply_instruction_to_passages,
        **kwargs,
    )
    encoder = model.model._first_module()
    if encoder.auto_model.config._attn_implementation == "flash_attention_2":
        # The Qwen3 code only use left padding in flash_attention_2 mode.
        encoder.tokenizer.padding_side = "left"
    return model


# Instructions of the authors' own evaluation (https://github.com/QwenLM/Qwen3-Embedding/tree/main/evaluation),
# for the tasks they submitted results for and where the prompt of the task in mteb is another one.
# The wording is theirs, typos included.
QWEN3_TASK_PROMPTS = {
    **dict.fromkeys(
        [
            "AFQMC",
            "ATEC",
            "ArmenianParaphrasePC",
            "BIOSSES",
            "BQ",
            "CTKFactsNLI",
            "Cmnli",
            "FaroeseSTS",
            "FinParaSTS",
            "GermanSTSBenchmark",
            "IndicCrosslingualSTS",
            "JSICK",
            "LCQMC",
            "Ocnli",
            "OpusparcusPC",
            "PAWSX",
            "PawsXPairClassification",
            "PpcPC",
            "QBQTC",
            "RTE3",
            "SICK-R",
            "STS12",
            "STS13",
            "STS14",
            "STS15",
            "STS16",
            "STS17",
            "STS22.v2",
            "STSB",
            "STSBenchmark",
            "STSES",
            "SemRel24STS",
            "SprintDuplicateQuestions",
            "SummEval",
            "TERRa",
            "TwitterSemEval2015",
            "TwitterURLCorpus",
            "XNLI",
            "indonli",
        ],
        "Retrieve semantically similar text",
    ),
    **dict.fromkeys(
        [
            "BUCC.v2",
            "BibleNLPBitextMining",
            "DiaBlaBitextMining",
            "FloresBitextMining",
            "IN22GenBitextMining",
            "IndicGenBenchFloresBitextMining",
            "NTREXBitextMining",
            "NollySentiBitextMining",
            "NusaTranslationBitextMining",
            "NusaXBitextMining",
            "Tatoeba",
        ],
        "Retrieve parallel sentences",
    ),
    "AILAStatutes": "Identifying the most relevant statutes for a given situation",
    "AfriSentiClassification": "Given a text, categorized by sentiment into positive, negative, or neutral",
    "AlloProfClusteringS2S.v2": "Identify the topic of document titles from Allo Prof dataset",
    "AlloprofReranking": "Given a question, retrieve passages that answer the question",
    "AppsRetrieval": "Given a question about code problem, retrieval code that can solve user's problem",
    "ArXivHierarchicalClusteringP2P": "Identify the main and secondary category of Arxiv papers based on the titles and abstracts",
    "ArXivHierarchicalClusteringS2S": "Identify the main and secondary category of Arxiv papers based on the titles",
    "BelebeleRetrieval": "Retrieval the relevant passage for the given query",
    "BigPatentClustering.v2": "Identify the category of documents from the Big Patent dataset",
    "BrazilianToxicTweetsClassification": "Given a tweet, classify its topic",
    "BulgarianStoreReviewSentimentClassfication": "Classify user reviews into positive or negative sentiment",
    "COIRCodeSearchNetRetrieval": "Given a code snippet, retrieve the comment corresponding to that code.",
    "CQADupstackGamingRetrieval": "Given a question, retrieve detailed question descriptions from Stackexchange that are duplicates to the given question",
    "CQADupstackRetrieval": "Given a question, retrieve detailed question descriptions from Stackexchange that are duplicates to the given question",
    "CQADupstackUnixRetrieval": "Given a question, retrieve detailed question descriptions from Stackexchange that are duplicates to the given question",
    "CSFDSKMovieReviewSentimentClassification": "Given a movie review, classify its rating on a scale from 0 to 5",
    "CataloniaTweetClassification": "Given a tweet, categorized by sentiment into AGAINST, FAVOR or NEUTRAL",
    "ClimateFEVERHardNegatives": "Given a claim about climate change, retrieve documents that support or refute the claim",
    "CodeEditSearchRetrieval": "Given a piece of code, retrieval code that in the ",
    "CodeFeedbackMT": "Given a question about coding, retrieval code or passage that can solve user's question",
    "CodeFeedbackST": "Given a question about coding, retrieval code or passage that can solve user's question",
    "CodeSearchNetCCRetrieval": "Given a code comment, retrieve the code snippet corresponding to that comment.",
    "CodeSearchNetRetrieval": "Given a code snippet, retrieve the comment corresponding to that code.",
    "CodeTransOceanContest": "Given a piece for code, retrieval semantically similar code",
    "CodeTransOceanDL": "Given a piece for code, retrieval semantically similar code",
    "Core17InstructionRetrieval": "Retrieval the relevant passage for the given query",
    "CosQA": "Given a question about coding, retrieval code or passage that can solve user's question",
    "CyrillicTurkicLangClassification": "Given a text, classify its language",
    "CzechProductReviewSentimentClassification": "Classify product reviews into positive or negative sentiment",
    "DBpediaClassification": "Given a Wikipedia articles, categorized it into classes based on its DBpedia ontology",
    "EstonianValenceClassification": "Given a news article, categorized by sentiment into negatiivne, positiivne, neutraalne or vastuolulin",
    "FEVERHardNegatives": "Given a claim, retrieve documents that support or refute the claim",
    "FilipinoShopeeReviewsClassification": "Given a shop review, classify its rating on a scale from 1 to 5",
    "FinancialPhrasebankClassification": "Given financial news, categorized by sentiment into positive, negative, or neutral",
    "GreekLegalCodeClassification": "Given a greek legal text, classify its topic",
    "GujaratiNewsClassification": "Given a Gujarati news articles, classify ist topic",
    "HALClusteringS2S.v2": "Identify the topic of titles from HAL",
    "HagridRetrieval": "Retrieval the relevant passage for the given query",
    "HotpotQAHardNegatives": "Given a multi-hop question, retrieve documents that can help answer the question",
    "IndicLangClassification": "Given a text, classify its language",
    "IndonesianIdClickbaitClassification": "Given an Indonesian news headlines, classify its into clickbait or non-clickbait",
    "IsiZuluNewsClassification": "Given a news article, classify its topic",
    "ItaCaseholdClassification": "Given a judgments, classify its topic",
    "KorHateSpeechMLClassification": "Given a Korean online news comments, classify its fine-grained hate speech classes",
    "KorSarcasmClassification": "Given a twitter, categorized it into sarcasm or not_sarcasm",
    "KurdishSentimentClassification": "Given a text, categorized by sentiment into positive or negative",
    "LEMBPasskeyRetrieval": "Retrieval the relevant passage for the given query",
    "LegalBenchCorporateLobbying": "Retrieval the relevant passage for the given query",
    "MIRACLRetrievalHardNegatives": "Retrieval relevant passage for the given query",
    "MLQARetrieval": "Retrieval the relevant passage for the given query",
    "MLQARetrieval.v2": "Retrieval the relevant passage for the given query",
    "MacedonianTweetSentimentClassification": "Given a Macedonian tweet, categorized by sentiment into positive, negative, or neutral",
    "MalteseNewsClassification": "Given a maltese new, classify its topic",
    "MasakhaNEWSClassification": "Classify the News in the given texts into one of the seven category: politics,sports,health,business,entertainment,technology,religion ",
    "MasakhaNEWSClusteringS2S": "Identify the topic or theme of the given news articles based on the titles",
    "MultiEURLEXMultilabelClassification": "Given a text, classify its topic",
    "MultiHateClassification": "Given a text, categorized by sentiment into hate or non-hate",
    "NepaliNewsClassification": "Given a news article, categorized it into business, entertainment or sports",
    "News21InstructionRetrieval": "Retrieval the relevant passage for the given query",
    "NusaParagraphEmotionClassification": "Given a paragraph, classify its emotion",
    "NusaX-senti": "Given a text, categorized by sentiment into positive or negative",
    "OdiaNewsClassification": "Given a news article, categorized it into business, entertainment or sports",
    "PAC": 'Classify the sentence into one of the two types: "BEZPIECZNE_POSTANOWIENIE_UMOWNE" and "KLAUZULA_ABUZYWNA"',
    "PlscClusteringP2P.v2": "Identify the category of titles+abstracts from Library of Science",
    "PoemSentimentClassification": "Gvien a poem, categorized by sentiment into positive, no_impact, negative or mixed",
    "PolEmo2.0-OUT": "Classify the sentiment of out-of-domain (products and school) online reviews",
    "PunjabiNewsClassification": "Given a news article, categorized it into two-classes",
    "Robust04InstructionRetrieval": "Retrieval the relevant passage for the given query",
    "RomaniBibleClustering": "Identify verses from the Bible in Kalderash Romani by book.",
    "RuBQReranking": "Given a question, retrieve Wikipedia passages that answer the question",
    "SIB200ClusteringS2S": "Identify the category of documents",
    "SentimentAnalysisHindi": "Given a hindi text, categorized by sentiment into positive, negative or neutral",
    "SinhalaNewsClassification": "Given a news article, categorized it into political, business, technology, sports and Entertainment",
    "SiswatiNewsClassification": "Given a news article, classify its topic",
    "SlovakMovieReviewSentimentClassification": "Given a movie review, categorized it into positive or negative",
    "StackOverflowQA": "Given a question about coding, retrieval code or passage that can solve user's question",
    "StatcanDialogueDatasetRetrieval": "Retrieval the relevant passage for the given query",
    "SwahiliNewsClassification": "Given a news article, classify its domain",
    "SwissJudgementClassification": "Given a news article, categorized it into approval or dismissal",
    "SyntheticText2SQL": "Given a user's question, retrieve SQL queries that are appropriate responses to the question",
    "Touche2020Retrieval.v3": "Given a question, retrieve detailed and persuasive arguments that answer the question",
    "TswanaNewsClassification": "Given a news article, classify its topic",
    "TweetTopicSingleClassification": "Gvien a twitter, classify its topic",
    "WebLINXCandidatesReranking": "Retrieval the relevant passage for the given query",
    "WikiCitiesClustering": "Identify of Wikipedia articles of cities by country",
    "WikiClusteringP2P.v2": "Identify the category of wiki passages",
    "WikipediaRerankingMultilingual": "Retrieval the relevant passage for the given query",
    "WikipediaRetrievalMultilingual": "Retrieval the relevant passage for the given query",
}

# In these tasks the authors also put the instruction in front of the documents.
QWEN3_DOCUMENT_INSTRUCTION_TASKS = {
    "AlloprofReranking",
    "ArguAna",
    "AskUbuntuDupQuestions",
    "CMedQAv1-reranking",
    "CMedQAv2-reranking",
    "CQADupstackGamingRetrieval",
    "CQADupstackUnixRetrieval",
    "MMarcoReranking",
    "MindSmallReranking",
    "RuBQReranking",
    "SciDocsRR",
    "StackOverflowDupQuestions",
    "T2Reranking",
    "VoyageMMarcoReranking",
    "WebLINXCandidatesReranking",
    "WikipediaRerankingMultilingual",
}


class Qwen3EmbeddingWrapper(InstructSentenceTransformerModel):
    """Sends the instructions of the authors' own evaluation."""

    def get_task_instruction(
        self, task_metadata: TaskMetadata, prompt_type: PromptType | None
    ) -> str:
        if (
            prompt_type == PromptType.document
            and task_metadata.name in QWEN3_DOCUMENT_INSTRUCTION_TASKS
        ):
            prompt_type = PromptType.query
        return super().get_task_instruction(task_metadata, prompt_type)


def qwen3_embedding_loader(
    model_name_or_path: str, revision: str, **kwargs: Any
) -> EncoderProtocol:
    return q3e_instruct_loader(
        model_name_or_path,
        revision,
        wrapper=Qwen3EmbeddingWrapper,
        prompts_dict=QWEN3_TASK_PROMPTS,
        # the instruction for documents is empty in most tasks
        apply_instruction_to_passages=True,
        **kwargs,
    )


Qwen3_Embedding_0B6 = ModelMeta(
    loader=qwen3_embedding_loader,
    name="Qwen/Qwen3-Embedding-0.6B",
    model_type=["dense"],
    languages=multilingual_langs,
    open_weights=True,
    revision="b22da495047858cce924d27d76261e96be6febc0",  # Commit of @tomaarsen
    release_date="2025-06-05",
    n_parameters=595776512,
    n_embedding_parameters=155309056,
    memory_usage_mb=1136,
    embed_dim=1024,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
    similarity_fn_name="cosine",
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=training_data,
    citation=QWEN3_CITATION,
)

Qwen3_Embedding_4B = ModelMeta(
    loader=qwen3_embedding_loader,
    name="Qwen/Qwen3-Embedding-4B",
    model_type=["dense"],
    languages=multilingual_langs,
    open_weights=True,
    revision="636cd9bf47d976946cdbb2b0c3ca0cb2f8eea5ff",  # Commit of @tomaarsen
    release_date="2025-06-05",
    n_parameters=4021774336,
    n_embedding_parameters=388262400,
    memory_usage_mb=7671,
    embed_dim=2560,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Qwen/Qwen3-Embedding-4B",
    similarity_fn_name="cosine",
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=training_data,
    citation=QWEN3_CITATION,
)

Qwen3_Embedding_8B = ModelMeta(
    loader=qwen3_embedding_loader,
    name="Qwen/Qwen3-Embedding-8B",
    model_type=["dense"],
    languages=multilingual_langs,
    open_weights=True,
    revision="4e423935c619ae4df87b646a3ce949610c66241c",  # Commit of @tomaarsen
    release_date="2025-06-05",
    n_parameters=7567295488,
    n_embedding_parameters=621219840,
    memory_usage_mb=14433,
    embed_dim=4096,
    max_tokens=32768,
    license="apache-2.0",
    reference="https://huggingface.co/Qwen/Qwen3-Embedding-8B",
    similarity_fn_name="cosine",
    framework=["Sentence Transformers", "PyTorch", "safetensors", "Transformers"],
    use_instructions=True,
    public_training_code=None,
    public_training_data=None,
    training_datasets=training_data,
    citation=QWEN3_CITATION,
)
