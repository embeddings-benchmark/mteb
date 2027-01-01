from __future__ import annotations

from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.model_meta import ModelMeta, ScoringFunction

from .sentence_transformers_models import sent_trf_training_dataset

INSTRUCTOR_CITATION = """@inproceedings{su_one_2023,
    title = "One Embedder, Any Task: Instruction-Finetuned Text Embeddings",
    author = "Su, Hongjin  and
      Shi, Weijia  and
      Kasai, Jungo  and
      Wang, Yizhong  and
      Hu, Yushi  and
      Ostendorf, Mari  and
      Yih, Wen-tau  and
      Smith, Noah A.  and
      Zettlemoyer, Luke  and
      Yu, Tao",
    editor = "Rogers, Anna  and
      Boyd-Graber, Jordan  and
      Okazaki, Naoaki",
    booktitle = "Findings of the {A}ssociation for {C}omputational {L}inguistics: {ACL} 2023",
    month = jul,
    year = "2023",
    address = "Toronto, Canada",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.findings-acl.71/",
    doi = "10.18653/v1/2023.findings-acl.71",
    pages = "1102--1121"
}"""

# MEDI (paper, Table 5): the sentence-transformers embedding-training-data, KILT, MedMCQA and 300 Super-NI tasks.
# Dataset of each example: task_name in https://huggingface.co/datasets/avsolatorio/medi-data (a re-upload of MEDI);
# source of each Super-NI task: its "Source" field in https://github.com/allenai/natural-instructions
INSTRUCTOR_TRAINING_DATA = sent_trf_training_dataset | {
    # embedding-training-data
    "NewsClassification",  # agnews, also Super-NI task379 and task1541
    "YahooAnswersTopicsClassification",  # yahoo_answers_title_answer
    "CodeSearchNetRetrieval",  # codesearchnet
    "COIRCodeSearchNetRetrieval",  # codesearchnet
    # KILT
    "FEVER",
    "HotpotQA",
    # Super-NI
    "AmazonPolarityClassification",  # task493, task494
    "ImdbClassification",  # task285
    "YelpReviewFullClassification",  # task1292
    "EmotionClassification",  # task875
    "FinancialPhrasebankClassification",  # task844
    "STSBenchmark",  # task1347 (GLUE STS-B)
    "STSBenchmarkMultilingualSTS",  # its English subset is STS-B
    "QuoraRetrieval",  # task1345 (GLUE QQP)
    "PawsXPairClassification",  # task400 (PAWS), English subset only
    "SciFact",  # task1587
    "BillSumUS",  # task1658
    "BillSumCA",  # task1658
    "WinoGrande",  # task029, task030, task031, task034, task035, task1391
    "PIQA",  # task080
    "SIQA",  # task384, task579, task580, task581
    "AlphaNLI",  # task067, task069, task072 (abductive_nli)
    # task683 and task684 use the OPP-115 policy texts with other labels
    "OPP115DataRetentionLegalBenchClassification",
    "OPP115DataSecurityLegalBenchClassification",
    "OPP115DoNotTrackLegalBenchClassification",
    "OPP115FirstPartyCollectionUseLegalBenchClassification",
    "OPP115InternationalAndSpecificAudiencesLegalBenchClassification",
    "OPP115PolicyChangeLegalBenchClassification",
    "OPP115ThirdPartySharingCollectionLegalBenchClassification",
    "OPP115UserAccessEditAndDeletionLegalBenchClassification",
    "OPP115UserChoiceControlLegalBenchClassification",
    # Not listed. Other data than the similar mteb task: amazon_review_2018, Super-NI jigsaw (Wikipedia talk
    # comments, not Civil Comments) and swag (not HellaSwag). Not checked: stackexchange duplicates,
    # specter_train_triples, S2ORC and Wizard of Wikipedia (FaithDial builds on it).
}


# As in InstructorEmbedding 1.0.1, the instruction is prepended as written, with no separator, and its tokens are
# left out of the pooling (include_prompt=False below). The published scores follow this; later code on GitHub also
# strips the instruction.
# https://github.com/xlang-ai/instructor-embedding/blob/619dda2bfbab22b3e623cb5893472eacae19f4a1/InstructorEmbedding/instructor.py#L332-L357
INSTRUCTOR_INSTRUCTION = "{instruction}"


# Instructions from the authors' MTEB evaluation, one table per model, both sides of retrieval and reranking:
# https://github.com/xlang-ai/instructor-embedding/tree/9a9742c130cef6e028af9f3bd582204c5bcfe96e/evaluation/MTEB/mteb
# Tasks built from one of those tasks (.v2, .v3, HardNegatives) use its instruction, and so do
# ArXivHierarchicalClustering*, which load the same data as ArxivClustering*.
INSTRUCTOR_BASE_PROMPTS: dict[str, str | dict[str, str]] = {
    "AmazonCounterfactualClassification": "Represent an amazon sentence for classifying whether the sentence is counterfactual or not: ",
    "AmazonPolarityClassification": "Represent the sentiment comment for retrieving a duplicate sentence: ",
    "AmazonReviewsClassification": "represent an amazon review sentence: ",
    "ArXivHierarchicalClusteringP2P": "Represent the science passage for retrieval: ",
    "ArXivHierarchicalClusteringS2S": "Represent the science statement for retrieval: ",
    "ArguAna": {
        "query": "Represent the Debate argument for retrieving a counter-argument: ",
        "document": "Represent the Counter debate argument: ",
    },
    "ArxivClusteringP2P": "Represent the science passage for retrieval: ",
    "ArxivClusteringS2S": "Represent the science statement for retrieval: ",
    "AskUbuntuDupQuestions": {
        "query": "Represent the Ubuntu question for reranking: ",
        "document": "Represent a Ubuntu question for reranking: ",
    },
    "BIOSSES": "Represent the Bio-medical statement: ",
    "Banking77Classification": "Represent the bank purpose for classification: ",
    "BiorxivClusteringP2P": "Represent the Bio-medicine passage for retrieval: ",
    "BiorxivClusteringP2P.v2": "Represent the Bio-medicine passage for retrieval: ",
    "BiorxivClusteringS2S": "Represent the biomedical statement for retrieval: ",
    "CQADupstackAndroidRetrieval": {
        "query": "Represent the Android question for retrieving answers: ",
        "document": "Represent the Android answer for retrieval: ",
    },
    "CQADupstackEnglishRetrieval": {
        "query": "Represent the English question for retrieving documents: ",
        "document": "Represent the English answer for retrieval: ",
    },
    "CQADupstackGamingRetrieval": {
        "query": "Represent the Gaming question for retrieving answers: ",
        "document": "Represent the Gaming answer for retrieval: ",
    },
    "CQADupstackGisRetrieval": {
        "query": "Represent the Gis question for retrieving answers: ",
        "document": "Represent the Gis answer for retrieval: ",
    },
    "CQADupstackMathematicaRetrieval": {
        "query": "Represent the Mathematical question for retrieving answers: ",
        "document": "Represent the Mathematical answer for retrieval: ",
    },
    "CQADupstackPhysicsRetrieval": {
        "query": "Represent the Physics question for retrieving answers: ",
        "document": "Represent the Physics answer for retrieval: ",
    },
    "CQADupstackProgrammersRetrieval": {
        "query": "Represent the Programming question for retrieving answers: ",
        "document": "Represent the Programming answer for retrieval: ",
    },
    "CQADupstackStatsRetrieval": {
        "query": "Represent the Statistical question for retrieving answers: ",
        "document": "Represent the Statistical answer for retrieval: ",
    },
    "CQADupstackTexRetrieval": {
        "query": "Represent the question for retrieving answers: ",
        "document": "Represent the answer for retrieval: ",
    },
    "CQADupstackUnixRetrieval": {
        "query": "Represent the Unix question for retrieving answers: ",
        "document": "Represent the Unix answer for retrieval: ",
    },
    "CQADupstackWebmastersRetrieval": {
        "query": "Represent the Webmaster question for retrieving answers: ",
        "document": "Represent the Webmaster answer: ",
    },
    "CQADupstackWordpressRetrieval": {
        "query": "Represent the Wordpress question for retrieving answers: ",
        "document": "Represent the Wordpress answer for retrieval: ",
    },
    "ClimateFEVER": {
        "query": "Represent the Climate question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "ClimateFEVERHardNegatives": {
        "query": "Represent the Climate question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "DBPedia": {
        "query": "Represent the Wikipedia sentence for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "EmotionClassification": "Represent an emotion sentence for classifying if the sentence is positive or not: ",
    "FEVER": {
        "query": "Represent the fact for retrieving supporting evidence: ",
        "document": "Represent the evidence for retrieval: ",
    },
    "FEVERHardNegatives": {
        "query": "Represent the fact for retrieving supporting evidence: ",
        "document": "Represent the evidence for retrieval: ",
    },
    "FiQA2018": {
        "query": "Represent the finance question for retrieving the supporting answers: ",
        "document": "Represent the finance answer for retrieval: ",
    },
    "HotpotQA": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "HotpotQAHardNegatives": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "ImdbClassification": "Represent an amazon review sentence for classifying emotion as positive or negative: ",
    "MSMARCO": {
        "query": "Represent the question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "MTOPDomainClassification": "represent a sentence; ",
    "MTOPIntentClassification": "Represent the sentence for determining its purpose as question_music, start_shuffle_music, get_call_time, get_reminder_location, is_true_recipes, ignore_call, get_contact_method, update_reminder, delete_alarm, set_default_provider_music, end_call, skip_track_music, create_timer, cancel_message, get_category_event, repeat_all_off_music, get_timer, add_time_timer, resume_music, add_to_playlist_music, update_reminder_location, set_rsvp_interested, pause_timer, update_timer, play_media, replay_music: ",
    "MassiveIntentClassification": "represent the sentence for classifying its purpose asweather_query, audio_volume_other, iot_cleaning, datetime_query, lists_remove, lists_createoradd, datetime_convert, play_music, iot_hue_lightdim, calendar_remove, iot_coffee, general_greet, alarm_query, calendar_set, recommendation_locations, lists_query or email_query: ",
    "MassiveScenarioClassification": "Represent a scene for determining the scene asplay, alarm, music, iot, audio, takeaway, datetime, recommendation, email, cooking, news or question answering: ",
    "MedrxivClusteringP2P": "Represent the medicine paragraph for retrieval: ",
    "MedrxivClusteringP2P.v2": "Represent the medicine paragraph for retrieval: ",
    "MedrxivClusteringS2S": "Represent the medicine statement for retrieving duplicate sentences: ",
    "MedrxivClusteringS2S.v2": "Represent the medicine statement for retrieving duplicate sentences: ",
    "MindSmallReranking": {
        "query": "Represent the news query for retrieving articles: ",
        "document": "Represent the news article for retrieval: ",
    },
    "NFCorpus": {
        "query": "Represent the Medicine question for retrieving a relevant document: ",
        "document": "Represent the medical document for retrieval: ",
    },
    "NQ": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "QuoraRetrieval": {
        "query": "Represent the Quora question for retrieving duplicate questions: ",
        "document": "Represent the Quora question for retrieving duplicate questions: ",
    },
    "RedditClustering": "represent a reddit community title: ",
    "RedditClusteringP2P": "represent a Reddit community passage: ",
    "SCIDOCS": {
        "query": "Represent a Science question for retrieving supporting papers: ",
        "document": "Represent the Science paper: ",
    },
    "SICK-R": "Represent the statement: ",
    "STS12": "Represent the statement, ",
    "STS13": "represent the statement, ",
    "STS14": "Represent the statement, ",
    "STS15": "Represent the post, ",
    "STS16": "Represent the post: ",
    "STS17": "Represent the sentence for classification: ",
    "STS22": "represent the statement: ",
    "STS22.v2": "represent the statement: ",
    "STSBenchmark": "represent the statement: ",
    "SciDocsRR": {
        "query": "Represent the Scientific title: ",
        "document": "Represent the Scientific document: ",
    },
    "SciFact": {
        "query": "Represent a Scientific query for retrieving a supporting passage; ",
        "document": "represent the Scientific passage for retrieval; ",
    },
    "SprintDuplicateQuestions": "represent the Sprint post for retrieving duplicate posts: ",
    "StackExchangeClustering": "Represent the question for retrieval: ",
    "StackExchangeClustering.v2": "Represent the question for retrieval: ",
    "StackExchangeClusteringP2P": "Represent the question and answer for retrieving duplicate question and answers: ",
    "StackExchangeClusteringP2P.v2": "Represent the question and answer for retrieving duplicate question and answers: ",
    "StackOverflowDupQuestions": {
        "query": "Represent the StackOverflow question: ",
        "document": "Represent a StackOverflow question: ",
    },
    "SummEval": "Represent the news sentence for retrieval: ",
    "SummEvalSummarization.v2": "Represent the news sentence for retrieval: ",
    "TRECCOVID": {
        "query": "Represent the Coronavirus question for retrieving supporting documents: ",
        "document": "Represent the Coronavirus document for retrieval: ",
    },
    "TRECCOVIDHardNegatives": {
        "query": "Represent the Coronavirus question for retrieving supporting documents: ",
        "document": "Represent the Coronavirus document for retrieval: ",
    },
    "Touche2020": {
        "query": "Represent a question: ",
        "document": "Represent an argument: ",
    },
    "Touche2020Retrieval.v3": {
        "query": "Represent a question: ",
        "document": "Represent an argument: ",
    },
    "ToxicConversationsClassification": "Represent a toxicity comment for classifying its toxicity as toxic or non-toxic: ",
    "TweetSentimentExtractionClassification": "Represent a Twitter sentence for classification: ",
    "TwentyNewsgroupsClustering": "Represent the news comment for retrieval: ",
    "TwentyNewsgroupsClustering.v2": "Represent the news comment for retrieval: ",
    "TwitterSemEval2015": "Represent the tweet post for retrieving duplicate comments: ",
    "TwitterURLCorpus": "represent a tweet post for retrieval: ",
}

INSTRUCTOR_LARGE_PROMPTS: dict[str, str | dict[str, str]] = {
    "AmazonCounterfactualClassification": "Represent a counter-factual sentence for classification: ",
    "AmazonPolarityClassification": "Represent the sentiment comment for retrieving a duplicate sentence: ",
    "AmazonReviewsClassification": "Represent a review for classification: ",
    "ArXivHierarchicalClusteringP2P": "Represent the science passage for retrieval: ",
    "ArXivHierarchicalClusteringS2S": "Represent the science statement for retrieval: ",
    "ArguAna": {
        "query": "Represent a Debate argument for retrieving a counter-argument: ",
        "document": "Represent a Counter-argument: ",
    },
    "ArxivClusteringP2P": "Represent the science passage for retrieval: ",
    "ArxivClusteringS2S": "Represent the science statement for retrieval: ",
    "AskUbuntuDupQuestions": {
        "query": "Represent the Ubuntu question for reranking: ",
        "document": "Represent the Ubuntu question for reranking: ",
    },
    "BIOSSES": "Represent the Bio-medical statement: ",
    "Banking77Classification": "Represent the bank purpose for classification: ",
    "BiorxivClusteringP2P": "Represent the Bio-medicine passage for retrieval: ",
    "BiorxivClusteringP2P.v2": "Represent the Bio-medicine passage for retrieval: ",
    "BiorxivClusteringS2S": "Represent the biomedical statement for retrieval: ",
    "CQADupstackAndroidRetrieval": {
        "query": "Represent the Android question for retrieving answers: ",
        "document": "Represent the Android answer for retrieval: ",
    },
    "CQADupstackEnglishRetrieval": {
        "query": "Represent the English question for retrieving documents: ",
        "document": "Represent the English answer for retrieval: ",
    },
    "CQADupstackGamingRetrieval": {
        "query": "Represent the Gaming question for retrieving answers: ",
        "document": "Represent the Gaming answer for retrieval: ",
    },
    "CQADupstackGisRetrieval": {
        "query": "Represent the Gis question for retrieving answers: ",
        "document": "Represent the Gis answer for retrieval: ",
    },
    "CQADupstackMathematicaRetrieval": {
        "query": "Represent the Mathematical question for retrieving answers: ",
        "document": "Represent the Mathematical answer for retrieval: ",
    },
    "CQADupstackPhysicsRetrieval": {
        "query": "Represent the Physics question for retrieving answers: ",
        "document": "Represent the Physics answer for retrieval: ",
    },
    "CQADupstackProgrammersRetrieval": {
        "query": "Represent the Programming question for retrieving answers: ",
        "document": "Represent the Programming answer for retrieval: ",
    },
    "CQADupstackStatsRetrieval": {
        "query": "Represent the Statistical question for retrieving answers: ",
        "document": "Represent the Statistical answer for retrieval: ",
    },
    "CQADupstackTexRetrieval": {
        "query": "Represent the question for retrieving answers: ",
        "document": "Represent the answer for retrieval: ",
    },
    "CQADupstackUnixRetrieval": {
        "query": "Represent the Unix question for retrieving answers: ",
        "document": "Represent the Unix answer for retrieval: ",
    },
    "CQADupstackWebmastersRetrieval": {
        "query": "Represent the Webmaster question for retrieving answers: ",
        "document": "Represent the Webmaster answer: ",
    },
    "CQADupstackWordpressRetrieval": {
        "query": "Represent the Wordpress question for retrieving answers: ",
        "document": "Represent the Wordpress answer for retrieval: ",
    },
    "ClimateFEVER": {
        "query": "Represent the Climate question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "ClimateFEVERHardNegatives": {
        "query": "Represent the Climate question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "DBPedia": {
        "query": "Represent the Wikipedia sentence for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "EmotionClassification": "Represent an emotion sentence for classifying the emotion: ",
    "FEVER": {
        "query": "Represent the fact for retrieving supporting evidence: ",
        "document": "Represent the evidence for retrieval: ",
    },
    "FEVERHardNegatives": {
        "query": "Represent the fact for retrieving supporting evidence: ",
        "document": "Represent the evidence for retrieval: ",
    },
    "FiQA2018": {
        "query": "Represent the finance question for retrieving the supporting answers: ",
        "document": "Represent the finance answer for retrieval: ",
    },
    "HotpotQA": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "HotpotQAHardNegatives": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "ImdbClassification": "Represent a review sentence for classifying emotion as positive or negative: ",
    "MSMARCO": {
        "query": "Represent the question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "MTOPDomainClassification": "Represent a sentence: ",
    "MTOPIntentClassification": "Represent the sentence for retrieval: ",
    "MassiveIntentClassification": "Represent the sentence for classifying the purpose as one of qa_maths, takeaway_order, weather_query, audio_volume_other, recommendation_movies, iot_cleaning, qa_stock, iot_hue_lighton, iot_hue_lightchange, alarm_remove, play_radio, transport_taxi, datetime_query, lists_remove, lists_createoradd, datetime_convert, play_music, iot_hue_lightdim, email_querycontact, qa_factoid, cooking_query, music_query, qa_currency, calendar_query, music_settings, music_dislikeness, audio_volume_mute, cooking_recipe, general_joke, play_game, news_query, recommendation_events, music_likeness, audio_volume_down, calendar_remove, iot_coffee, transport_traffic, iot_wemo_off, email_sendemail, iot_hue_lightup, social_query, social_post, iot_hue_lightoff, transport_query, general_greet, play_podcasts, alarm_query, calendar_set, alarm_set, transport_ticket, general_quirky, audio_volume_up, iot_wemo_on, qa_definition, recommendation_locations, play_audiobook, email_addcontact, takeaway_query, lists_query or email_query: ",
    "MassiveScenarioClassification": "Represent the scene for classifying its scene as one of calendar, play, general, alarm, music, iot, audio, takeaway, datetime, recommendation, social, lists, email, transport, cooking, weather, news or qa: ",
    "MedrxivClusteringP2P": "Represent the medicine paragraph for retrieval: ",
    "MedrxivClusteringP2P.v2": "Represent the medicine paragraph for retrieval: ",
    "MedrxivClusteringS2S": "Represent the medicine statement for retrieving duplicate sentences: ",
    "MedrxivClusteringS2S.v2": "Represent the medicine statement for retrieving duplicate sentences: ",
    "MindSmallReranking": {
        "query": "Represent the news query for retrieving articles: ",
        "document": "Represent the news article for retrieval: ",
    },
    "NFCorpus": {
        "query": "Represent the Medicine question for retrieving a relevant document: ",
        "document": "Represent the medical document for retrieval: ",
    },
    "NQ": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "QuoraRetrieval": {
        "query": "Represent the Quora question for retrieving duplicate questions: ",
        "document": "Represent the Quora question for retrieving duplicate questions: ",
    },
    "RedditClustering": "represent a reddit community title: ",
    "RedditClusteringP2P": "represent a Reddit community passage: ",
    "SCIDOCS": {
        "query": "Represent a Science question for retrieving supporting papers: ",
        "document": "Represent the Science paper: ",
    },
    "SICK-R": "Represent the statement: ",
    "STS12": "Represent the statement: ",
    "STS13": "represent the statement: ",
    "STS14": "Represent the statement: ",
    "STS15": "Represent the statement: ",
    "STS16": "Represent the statement: ",
    "STS17": "Represent the sentence for classification: ",
    "STS22": "represent the statement: ",
    "STS22.v2": "represent the statement: ",
    "STSBenchmark": "represent the statement: ",
    "SciDocsRR": {
        "query": "Represent the Scientific title: ",
        "document": "Represent the Scientific document: ",
    },
    "SciFact": {
        "query": "Represent a Scientific query for retrieving a supporting passage; ",
        "document": "represent the Scientific passage for retrieval; ",
    },
    "SprintDuplicateQuestions": "represent the Sprint post for retrieving duplicate posts: ",
    "StackExchangeClustering": "Represent the question for retrieval: ",
    "StackExchangeClustering.v2": "Represent the question for retrieval: ",
    "StackExchangeClusteringP2P": "Represent the question and answer for retrieving duplicate question and answers: ",
    "StackExchangeClusteringP2P.v2": "Represent the question and answer for retrieving duplicate question and answers: ",
    "StackOverflowDupQuestions": {
        "query": "Represent the StackOverflow question: ",
        "document": "Represent the StackOverflow question: ",
    },
    "SummEval": "Represent the news sentence for retrieval: ",
    "SummEvalSummarization.v2": "Represent the news sentence for retrieval: ",
    "TRECCOVID": {
        "query": "Represent the Coronavirus question for retrieving supporting documents: ",
        "document": "Represent the Coronavirus document for retrieval: ",
    },
    "TRECCOVIDHardNegatives": {
        "query": "Represent the Coronavirus question for retrieving supporting documents: ",
        "document": "Represent the Coronavirus document for retrieval: ",
    },
    "Touche2020": {
        "query": "Represent a question: ",
        "document": "Represent an argument: ",
    },
    "Touche2020Retrieval.v3": {
        "query": "Represent a question: ",
        "document": "Represent an argument: ",
    },
    "ToxicConversationsClassification": "Represent a toxicity comment for classifying its toxicity as toxic or non-toxic: ",
    "TweetSentimentExtractionClassification": "Represent a Tweet sentence for classification: ",
    "TwentyNewsgroupsClustering": "Represent the news comment for retrieval: ",
    "TwentyNewsgroupsClustering.v2": "Represent the news comment for retrieval: ",
    "TwitterSemEval2015": "Represent the tweet post for retrieving duplicate comments: ",
    "TwitterURLCorpus": "represent a tweet post for retrieval: ",
}

INSTRUCTOR_XL_PROMPTS: dict[str, str | dict[str, str]] = {
    "AmazonCounterfactualClassification": "Represent Daily casual counter-sentences for categorization as correct-sentences or counter-sentences: ",
    "AmazonPolarityClassification": "Represent the sentiment comment for retrieving a duplicate sentence: ",
    "AmazonReviewsClassification": "Represent an amazon review sentence to find the emoation; ",
    "ArXivHierarchicalClusteringP2P": "Represent the science passage for retrieval: ",
    "ArXivHierarchicalClusteringS2S": "Represent the Science statements for retrieval: ",
    "ArguAna": {
        "query": "Represent Debating conversations to retrieve a counter-argument: ",
        "document": "Represent counter-arguments: ",
    },
    "ArxivClusteringP2P": "Represent the science passage for retrieval: ",
    "ArxivClusteringS2S": "Represent the Science statements for retrieval: ",
    "AskUbuntuDupQuestions": {
        "query": "Represent the Ubuntu question to retrieve a duplicate question: ",
        "document": "Represent the Ubuntu question: ",
    },
    "BIOSSES": "represent the Biological statement: ",
    "Banking77Classification": "Represent the bank77 purposes for retrieving its bank intent: ",
    "BiorxivClusteringP2P": "Represent the Biological passage for retrieval: ",
    "BiorxivClusteringP2P.v2": "Represent the Biological passage for retrieval: ",
    "BiorxivClusteringS2S": "Represent the biological statement for retrieval; ",
    "CQADupstackAndroidRetrieval": {
        "query": "Represent the Android question for retrieving answers: ",
        "document": "Represent the Android answer for retrieval: ",
    },
    "CQADupstackEnglishRetrieval": {
        "query": "Represent the English question for retrieving documents: ",
        "document": "Represent the English answer for retrieval: ",
    },
    "CQADupstackGamingRetrieval": {
        "query": "Represent the Gaming question for retrieving answers: ",
        "document": "Represent the Gaming answer for retrieval: ",
    },
    "CQADupstackGisRetrieval": {
        "query": "Represent the Gis question for retrieving answers: ",
        "document": "Represent the Gis answer for retrieval: ",
    },
    "CQADupstackMathematicaRetrieval": {
        "query": "Represent the Mathematical question for retrieving answers: ",
        "document": "Represent the Mathematical answer for retrieval: ",
    },
    "CQADupstackPhysicsRetrieval": {
        "query": "Represent the Physics question for retrieving answers: ",
        "document": "Represent the Physics answer for retrieval: ",
    },
    "CQADupstackProgrammersRetrieval": {
        "query": "Represent the Programming question for retrieving answers: ",
        "document": "Represent the Programming answer for retrieval: ",
    },
    "CQADupstackStatsRetrieval": {
        "query": "Represent the Statistical question for retrieving answers: ",
        "document": "Represent the Statistical answer for retrieval: ",
    },
    "CQADupstackTexRetrieval": {
        "query": "Represent the question for retrieving answers: ",
        "document": "Represent the answer for retrieval: ",
    },
    "CQADupstackUnixRetrieval": {
        "query": "Represent the Unix questions to retrieve a supporting answer: ",
        "document": "Represent the Unix answers for retrieval: ",
    },
    "CQADupstackWebmastersRetrieval": {
        "query": "Represent the Webmaster question for retrieving answers: ",
        "document": "Represent the Webmaster answer: ",
    },
    "CQADupstackWordpressRetrieval": {
        "query": "Represent the Wordpress question for retrieving answers: ",
        "document": "Represent the Wordpress answer for retrieval: ",
    },
    "ClimateFEVER": {
        "query": "Represent the Climate question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "ClimateFEVERHardNegatives": {
        "query": "Represent the Climate question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "DBPedia": {
        "query": "Represent the Wikipedia questions to retrieve a supporting document: ",
        "document": "Represent the Wikipedia documents for retrieval: ",
    },
    "EmotionClassification": "Represent the amazon emotion sentence for classifying the emotion: ",
    "FEVER": {
        "query": "Represent the fact for retrieving supporting evidence: ",
        "document": "Represent the evidence for retrieval: ",
    },
    "FEVERHardNegatives": {
        "query": "Represent the fact for retrieving supporting evidence: ",
        "document": "Represent the evidence for retrieval: ",
    },
    "FiQA2018": {
        "query": "Represent the finance questions to retrieve a supporting answer: ",
        "document": "Represent the finance answers for retrieval: ",
    },
    "HotpotQA": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "HotpotQAHardNegatives": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "ImdbClassification": "Represent a review sentence for classifying emotion as positive or negative: ",
    "MSMARCO": {
        "query": "Represent the question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "MTOPDomainClassification": "represent a MTO sentence to retrieve the task intention: ",
    "MTOPIntentClassification": "Represent an mto sentence for retrieving its behind task intention: ",
    "MassiveIntentClassification": "Represent the sentence for categorizing its task intent as qa_maths, takeaway_order, audio_volume_other, recommendation_movies, iot_cleaning, qa_stock, or recommendation_locations: ",
    "MassiveScenarioClassification": "represent an ms sentence for retrieving its intent: ",
    "MedrxivClusteringP2P": "Represent the Biological paragraph for retrieval: ",
    "MedrxivClusteringP2P.v2": "Represent the Biological paragraph for retrieval: ",
    "MedrxivClusteringS2S": "Represent the Biological statement for clustering biological statements: ",
    "MedrxivClusteringS2S.v2": "Represent the Biological statement for clustering biological statements: ",
    "MindSmallReranking": {
        "query": "Represent the news query for retrieving articles: ",
        "document": "Represent the news article for retrieval: ",
    },
    "NFCorpus": {
        "query": "Represent the nutrition facts to retrieve Public medical articles: ",
        "document": "Represent the Public medical articles for retrieval: ",
    },
    "NQ": {
        "query": "Represent the Wikipedia question for retrieving supporting documents: ",
        "document": "Represent the document for retrieval: ",
    },
    "QuoraRetrieval": {
        "query": "Represent the Quora question to retrieve question: ",
        "document": "Represent the Quora question to retrieve question: ",
    },
    "RedditClustering": "represent the Reddit community title: ",
    "RedditClusteringP2P": "represent a Reddit community passage: ",
    "SCIDOCS": {
        "query": "Represent a Science question for retrieving supporting papers: ",
        "document": "Represent the Science paper: ",
    },
    "SICK-R": "Represent a post: ",
    "STS12": "represent texts, ",
    "STS13": "represent a casual post, ",
    "STS14": "Represent a post; ",
    "STS15": "Represent a posts,,, ",
    "STS16": "Represent posts: ",
    "STS17": "Represent a statement, ",
    "STS22": "represent the statement: ",
    "STS22.v2": "represent the statement: ",
    "STSBenchmark": "represent posts, ",
    "SciDocsRR": {
        "query": "Represent the Science question: ",
        "document": "Represent the Science document: ",
    },
    "SciFact": {
        "query": "Represent the Scientific queries for retrieving a supporting passage: ",
        "document": "represent the scientific paragraph for retrieval: ",
    },
    "SprintDuplicateQuestions": "represent the Sprint questions for retrieving relevant posts, ",
    "StackExchangeClustering": "Represent a question for retrieval: ",
    "StackExchangeClustering.v2": "Represent a question for retrieval: ",
    "StackExchangeClusteringP2P": "Represent the question and answer passage for retrieving relevant question and answer passages: ",
    "StackExchangeClusteringP2P.v2": "Represent the question and answer passage for retrieving relevant question and answer passages: ",
    "StackOverflowDupQuestions": {
        "query": "Represent the StackOverflow question: ",
        "document": "Represent the StackOverflow question: ",
    },
    "SummEval": "Represent the news statement for retrieval: ",
    "SummEvalSummarization.v2": "Represent the news statement for retrieval: ",
    "TRECCOVID": {
        "query": "Represent the Coronavirus questions to retrieve a supporting document: ",
        "document": "Represent the Coronavirus documents for retrieval: ",
    },
    "TRECCOVIDHardNegatives": {
        "query": "Represent the Coronavirus questions to retrieve a supporting document: ",
        "document": "Represent the Coronavirus documents for retrieval: ",
    },
    "Touche2020": {
        "query": "Represent questions: ",
        "document": "Represent arguments: ",
    },
    "Touche2020Retrieval.v3": {
        "query": "Represent questions: ",
        "document": "Represent arguments: ",
    },
    "ToxicConversationsClassification": "Represent a toxicity comment for classifying its toxicity as toxic or non-toxic: ",
    "TweetSentimentExtractionClassification": "Represent Daily-life spoken sentences for categorization; Input: ",
    "TwentyNewsgroupsClustering": "Represent the news comment for clustering; ",
    "TwentyNewsgroupsClustering.v2": "Represent the news comment for clustering; ",
    "TwitterSemEval2015": "Represent the twitter post for retrieving comments: ",
    "TwitterURLCorpus": "represent a Twitter posts for retrieval: ",
}


instructor_base = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=INSTRUCTOR_INSTRUCTION,
        include_prompt=False,
        prompts_dict=INSTRUCTOR_BASE_PROMPTS,
    ),
    name="hkunlp/instructor-base",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="0b2f22542d2bd6d60dbff22d22f12c15e6562736",
    release_date="2022-12-20",
    n_parameters=110_218_368,
    n_embedding_parameters=24_674_304,
    memory_usage_mb=420,
    embed_dim=768,
    license="apache-2.0",
    max_tokens=512,
    reference="https://huggingface.co/hkunlp/instructor-base",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers"],
    use_instructions=True,
    public_training_code="https://github.com/xlang-ai/instructor-embedding",
    public_training_data="https://drive.google.com/file/d/1vZ5c2oJNonGOvXzppNg5mHz24O6jcc52/view?usp=sharing",
    training_datasets=INSTRUCTOR_TRAINING_DATA,
    adapted_from="sentence-transformers/gtr-t5-base",
    citation=INSTRUCTOR_CITATION,
)


instructor_large = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=INSTRUCTOR_INSTRUCTION,
        include_prompt=False,
        prompts_dict=INSTRUCTOR_LARGE_PROMPTS,
    ),
    name="hkunlp/instructor-large",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="54e5ffb8d484de506e59443b07dc819fb15c7233",
    release_date="2022-12-20",
    n_parameters=335_726_080,
    n_embedding_parameters=32_899_072,
    memory_usage_mb=1281,
    embed_dim=768,  # after 2_Dense (1024 -> 768)
    license="apache-2.0",
    max_tokens=512,
    reference="https://huggingface.co/hkunlp/instructor-large",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers"],
    use_instructions=True,
    public_training_code="https://github.com/xlang-ai/instructor-embedding",
    public_training_data="https://drive.google.com/file/d/1vZ5c2oJNonGOvXzppNg5mHz24O6jcc52/view?usp=sharing",
    training_datasets=INSTRUCTOR_TRAINING_DATA,
    adapted_from="sentence-transformers/gtr-t5-large",
    citation=INSTRUCTOR_CITATION,
)


instructor_xl = ModelMeta(
    loader=InstructSentenceTransformerModel,
    loader_kwargs=dict(
        instruction_template=INSTRUCTOR_INSTRUCTION,
        include_prompt=False,
        prompts_dict=INSTRUCTOR_XL_PROMPTS,
    ),
    name="hkunlp/instructor-xl",
    model_type=["dense"],
    languages=["eng-Latn"],
    open_weights=True,
    revision="ce48b213095e647a6c3536364b9fa00daf57f436",
    release_date="2022-12-20",
    n_parameters=1_241_696_256,
    n_embedding_parameters=32_899_072,
    memory_usage_mb=4737,
    embed_dim=768,  # after 2_Dense (1024 -> 768)
    license="apache-2.0",
    max_tokens=512,
    reference="https://huggingface.co/hkunlp/instructor-xl",
    similarity_fn_name=ScoringFunction.COSINE,
    framework=["Sentence Transformers", "PyTorch", "Transformers"],
    use_instructions=True,
    public_training_code="https://github.com/xlang-ai/instructor-embedding",
    public_training_data="https://drive.google.com/file/d/1vZ5c2oJNonGOvXzppNg5mHz24O6jcc52/view?usp=sharing",
    training_datasets=INSTRUCTOR_TRAINING_DATA,
    adapted_from="sentence-transformers/gtr-t5-xl",
    citation=INSTRUCTOR_CITATION,
)
