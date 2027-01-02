"""Test if the task in MTEB doesn't contain common errors such as duplicates, train/test leakage etc.

These tests are not perfect, but should encourage contributors to re-examine the dataset.
"""

import math
import warnings
from collections import Counter
from typing import Any, cast

import pytest

from mteb.abstasks import AbsTask
from mteb.abstasks.image.image_text_pair_classification import (
    AbsTaskImageTextPairClassification,
)
from mteb.get_tasks import get_tasks
from mteb.types.statistics import (
    AudioStatistics,
    ImageStatistics,
    LabelStatistics,
    RelevantDocsStatistics,
    ScoreStatistics,
    SplitDescriptiveStatistics,
    TextStatistics,
    TopRankedStatistics,
    VideoStatistics,
)

KNOWN_ISSUES: dict[str, list[str]] = {
    "short_text": [
        "WikimediaLandmarkVehicleVT2IRetrieval",  # complete words such as "map" or "夜景" (night view)
        "AfriMCQAIA2TEngRetrieval",  # a correct answer can be one character, such as a count
        "AfriMCQAIA2TRetrieval",  # a correct answer can be one character, such as a count
        "AfriMCQAIT2TRetrieval",  # a correct answer can be one character, such as a count
        "ARCChallenge",
        "AVMemeExamVideoAudioCentricQA",
        "AVMemeExamVideoCentricQA",
        "AVQAVideoAudioCentricQA",
        "AVQAVideoCentricQA",
        "AfriSentiClassification",
        "AlphaNLI",
        "AmazonPolarityVNClassification",
        "AmazonReviewsVNClassification",
        "AngryTweetsClassification",
        "ArguAna",
        "ArguAna-Fa",
        "ArguAna-NL",
        "ArguAna-NL.v2",
        "ArguAna-PL",
        "ArxivClusteringS2S",
        "BLINKIT2TMultiChoice",
        "BLINKIT2TRetrieval",
        "BQ",
        "BSARDRetrieval",
        "BSARDRetrieval.v2",
        "BengaliDocumentClassification",
        "BibleNLPBitextMining",
        "BioVITAA2TReranking",  # genus-level text is the bare genus name, which can be 3 characters
        "BioVITAI2TReranking",
        "BioVITAT2AReranking",
        "BioVITAT2IReranking",
        "BlurbsClusteringS2S",
        "BlurbsClusteringS2S.v2",
        "BornholmBitextMining",
        "BrightBiologyRetrieval",
        "BrightEarthScienceRetrieval",
        "BrightEconomicsRetrieval",
        "BrightPsychologyRetrieval",
        "BrightRetrieval",
        "BrightRoboticsRetrieval",
        "BrightStackoverflowRetrieval",
        "BrightSustainableLivingRetrieval",
        "BuiltBenchClusteringS2S",
        "CExaPPC",
        "CLSClusteringP2P",
        "CLSClusteringS2S",
        "CLSClusteringS2S.v2",
        "CMedQAv1-reranking",
        "COIRCodeSearchNetRetrieval",
        "CQADupstackEnglishRetrieval-Fa",
        "CQADupstackGamingRetrieval-Fa",
        "CQADupstackMathematicaRetrieval-Fa",
        "CQADupstackPhysicsRetrieval-Fa",
        "CQADupstackStatsRetrieval-Fa",
        "CQADupstackTexRetrieval-Fa",
        "CQADupstackUnixRetrieval-Fa",
        "CQADupstackWebmastersRetrieval-Fa",
        "CQADupstackWordpressRetrieval-Fa",
        "CSFDCZMovieReviewSentimentClassification",
        "CSFDSKMovieReviewSentimentClassification",
        "CVBenchCount",
        "CVBenchDepth",
        "CVBenchDistance",
        "ClimateFEVER",
        "ClimateFEVER-Fa",
        "ClimateFEVER-NL",
        "ClimateFEVER-VN",
        "ClimateFEVERHardNegatives",
        "ClimateFEVERHardNegatives.v2",
        "ClothoA2TRetrieval",
        "ClothoT2ARetrieval",
        "CmedqaRetrieval",
        "Cmnli",
        "CodeFeedbackMT",
        "CodeFeedbackST",
        "CodeRAGLibraryDocumentationSolutions",
        "CodeRAGOnlineTutorials",
        "CodeRAGProgrammingSolutions",
        "CodeRAGStackoverflowPosts",
        "CodeSearchNetRetrieval",
        "CommonVoiceMini17A2TRetrieval",
        "CommonVoiceMini17T2ARetrieval",
        "CommonVoiceMini21A2TRetrieval",
        "CommonVoiceMini21T2ARetrieval",
        "CovidQA",
        "CovidRetrieval",
        "CzechProductReviewSentimentClassification",
        "CzechSoMeSentimentClassification",
        "DBPedia-Fa",
        "DBPedia-PL",
        "DBPedia-PLHardNegatives",
        "DKHateClassification",
        "DanishMedicinesAgencyBitextMining",
        "DanishPoliticalCommentsClassification",
        "DanRAGT2ITRetrieval",  # some image-bearing pages have no extracted text
        "DiaBlaBitextMining",
        "DuRetrieval",
        "DutchNewsArticlesRetrieval",
        "EDIST2ITRetrieval",
        "ESCIReranking",
        "EcomRetrieval",
        "EmitClassification",
        "EnglishFinance4Retrieval",
        "FEVER",
        "FEVER-NL",
        "FEVER-VN",
        "FEVERHardNegatives",
        "FEVERHardNegatives.v2",
        "FaithDial",
        "FalseFriendsGermanEnglish",
        "FiQA-PL",
        "FiQA2018",
        "FiQADecontaminated",
        "FiQA2018-Fa",
        "FiQA2018-NL",
        "FilipinoHateSpeechClassification",
        "FineGrainOCRITClustering",  # OCR can be short, but every sample also has a product image
        "FinParaSTS",
        "FinToxicityClassification",
        "FrenchBookReviews",
        "FrenkEnClassification",
        "FrenkHrClassification",
        "FrenkSlClassification",
        "GeoreviewClassification",
        "GerDaLIR",
        "GermanPoliticiansTwitterSentimentClassification",
        "GreenNodeTableMarkdownRetrieval",
        "HALClusteringS2S",
        "HUMECore17InstructionReranking",
        "HUMEMultilingualSentimentClassification",
        "HUMENews21InstructionReranking",
        "HUMEToxicConversationsClassification",
        "HUMETweetSentimentExtractionClassification",
        "HatefulMemesI2TRetrieval",
        "HatefulMemesI2TRetrieval.v2",
        "HatefulMemesT2IRetrieval",
        "HatefulMemesT2IRetrieval.v2",
        "HeadlineClassification",
        "HebrewSentimentAnalysis",
        "HellaSwag",
        "HiFiTTSA2TRetrieval",
        "HiFiTTST2ARetrieval",
        "HindiDiscourseClassification",
        "HotpotQA-Fa",
        "HumanConceptsClustering",  # single-word concept items (e.g. "Bat", "Cat") are intentionally short by design
        "HumanConceptsClustering.v2",
        "IFIRFiQA",
        "IFIRFire",
        "IN22ConvBitextMining",
        "IWSLT2017BitextMining",
        "IconclassClassification",
        "ImageCoDe",
        "ImageCoDe.v2",
        "ImageCoDeT2IRetrieval",
        "ImageCoDeT2IRetrieval.v2",
        "IndicCrosslingualSTS",
        "IndicLangClassification",
        "IndicNLPNewsClassification",
        "JDReview",
        "JDReview.v2",
        "JaGovFaqsRetrieval",
        "JamAltLyricA2TRetrieval",
        "JamAltLyricT2ARetrieval",
        "JinaVDRGitHubReadmeRetrieval",
        "KorHateSpeechMLClassification",
        "KorNLI",
        "KorSarcasmClassification",
        "LASSA2TRetrieval",
        "LASST2ARetrieval",
        "LanguageClassification",
        "LibriTTSA2TRetrieval",
        "LibriTTST2ARetrieval",
        "LinceMTBitextMining",
        "LitSearchRetrieval",
        "LitSearchRetrieval.v2",  # same corpus as v1
        "LivedoorNewsClustering",
        "LoTTE",
        "MELDAudioVideoZeroShot",
        "MELDVideoZeroShot",
        "MIRACLRetrieval",
        "MIRACLRetrievalHardNegatives",
        "MIRACLRetrievalHardNegatives.v2",
        "MKQARetrieval",
        "MLQuestions",
        "MMDocIRT2ITRetrieval",
        "MMARAT2TReranking",  # original answer options include valid short answers such as counts and "Yes"/"No"
        "MMVUVideoCentricQA",
        "MMarcoRetrieval",
        "MMarcoRetrievalMultilingual",  # CJK languages (ja, zh) have short queries and some translations (id, vi) are truncated in the original source dataset
        "MSMARCO",
        "MSMARCO-Fa",
        "MSMARCO-PL",
        "MSMARCO-VN",
        "MTOPDomainClassification",
        "MTOPDomainVNClassification",
        "MTOPIntentClassification",
        "MTOPIntentVNClassification",
        "MasakhaNEWSClassification",
        "MassiveIntentClassification",
        "MassiveIntentVNClassification",
        "MassiveScenarioClassification",
        "MassiveScenarioVNClassification",
        "MedicalRetrieval",
        "MemotionI2TRetrieval",
        "MintakaRetrieval",
        "MovieReviewSentimentClassification",
        "MrTidyRetrieval",
        "MultiHateClassification",
        "MultiLongDocReranking",
        "MultiLongDocRetrieval",
        "MultilingualNanoDBPediaRetrieval",
        "MultilingualNanoFiQA2018Retrieval",
        "MultilingualNanoMSMARCORetrieval",
        "MultilingualNanoNFCorpusRetrieval",
        "MultilingualNanoNQRetrieval",
        "MultilingualNanoQuoraRetrieval",
        "MultilingualNanoSCIDOCSRetrieval",
        "MultilingualNanoTouche2020Retrieval",
        "MultilingualSentimentClassification",
        "MyanmarNews",
        "MyanmarNews.v2",
        "NExTQAVideoCentricQA",
        "NFCorpus",
        "NFCorpusDecontaminated",
        "NFCorpus-Fa",
        "NFCorpus-NL",
        "NFCorpus-NL.v2",
        "NFCorpus-PL",
        "NFCorpus-VN",
        "NLPTwitterAnalysisClassification",
        "NLPTwitterAnalysisClustering",
        "NQ-Fa",
        "NTREXBitextMining",
        "NamaaMrTydiReranking",
        "NanoDBPediaRetrieval",
        "NanoFiQA2018Retrieval",
        "NanoMSMARCO-VN",
        "NanoNQRetrieval",
        "NanoQuoraRetrieval",
        "NanoSCIDOCSRetrieval",
        "NanoTouche2020Retrieval",
        "NeuCLIR2022Retrieval",
        "NeuCLIR2022RetrievalHardNegatives",
        "NeuCLIR2023Retrieval",
        "NeuCLIR2023RetrievalHardNegatives",
        "News21InstructionRetrieval",
        "NoRecClassification",
        "NollySentiBitextMining",
        "NorQuadRetrieval",
        "NovelQA",
        "OVENIT2TRetrieval",
        "Ocnli",
        "OdiaNewsClassification",
        "OmniVideoBenchVideoAudioCentricQA",
        "OmniVideoBenchVideoCentricQA",
        "OnlineShopping",
        "OnlineStoreReviewSentimentClassification",
        "OpenTenderRetrieval",
        "OverrulingLegalBenchClassification",
        "PAWSX",
        "PIQA",
        "ParsinluEntail",
        "PawsXPairClassification",
        "PeerQA",
        "PerceptionTestVideoAudioCentricQA",
        "PerceptionTestVideoCentricQA",
        "PersianTextEmotion",
        "PersianWebDocumentRetrieval",
        "PhincBitextMining",
        "PolEmo2.0-IN",
        "PolEmo2.0-OUT",
        "PubChemSMILESBitextMining",
        "PubChemSynonymPC",
        "QBQTC",
        "Quail",
        "Query2Query",
        "Quora-NL",
        "Quora-PL",
        "Quora-PLHardNegatives",
        "QuoraRetrieval",
        "QuoraRetrievalDecontaminated",
        "QuoraRetrieval-Fa",
        "QuoraRetrieval-Fa.v2",
        "QuoraRetrievalHardNegatives",
        "QuoraRetrievalHardNegatives.v2",
        "R2MEDBiologyRetrieval",
        "RestaurantReviewSentimentClassification",
        "RiaNewsRetrieval",
        "RiaNewsRetrievalHardNegatives",
        "RiaNewsRetrievalHardNegatives.v2",
        "RomanianReviewsSentiment",
        "RomanianSentimentClassification",
        "RuBQReranking",
        "RuBQRetrieval",
        "RuNLUIntentClassification",
        "RuReviewsClassification",
        "SCIDOCS-Fa",
        "SDSKoPubVDRT2ITRetrieval",
        "SIQA",
        "SNLRetrieval",
        "STS12",
        "STS22",
        "STSB",
        "STSBenchmarkMultilingualSTS",
        # full repository snapshots include genuinely tiny files (empty __init__.py, py.typed, "{}" JSON fixtures)
        "SWEBenchLiveRetrieval",
        "SWEBenchPlusPlusRetrieval",
        "SWEPolyBenchRetrieval",
        "SWEbenchCodeRetrieval",
        "SentimentDKSF",
        "SinhalaNewsClassification",
        "SlovakMovieReviewSentimentClassification",
        "SlovakPharmacyDrMaxReranking",  # real e-commerce search-query log; 2/4676 queries are 1-char noise
        "SpanishNewsClusteringP2P",
        "SpeechCommandsZeroshotv0.01",
        "SpeechCommandsZeroshotv0.02",
        "SummEvalFr",  # a genuinely empty machine-generated summary is present in the upstream data
        "SummEvalFrSummarization.v2",  # same, this is the .v2 revision of SummEvalFr
        "SweRecClassification",
        "SwedishPatentCPCGroupClassification",
        "SwedishPatentCPCSubclassClassification",
        "SwedishSentimentClassification",
        "SwednClusteringS2S",
        "SwingBenchRetrieval",  # repository snapshot with tiny files, as SWEBench*Retrieval above
        "SynPerChatbotRAGTopicsRetrieval",
        "SynPerChatbotTopicsRetrieval",
        "SynPerQARetrieval",
        "T2Reranking",
        "T2Retrieval",
        "TNews",
        "TNews.v2",
        "TRECCOVID",
        "TrecCOVIDDecontaminated",
        "TRECCOVID-Fa",
        "TRECCOVID-NL",
        "TRECCOVID-PL",
        "TRECDL2019",
        "TRECDL2020",
        "TUBerlinT2IRetrieval",
        "TalemaaderPC",
        "Tatoeba",
        "TempReasonL2Context",
        "TempReasonL2Fact",
        "TempReasonL2Pure",
        "TempReasonL3Context",
        "TempReasonL3Fact",
        "TempReasonL3Pure",
        "ThuNewsClusteringS2S",
        "ToolRetrieval",
        "Touche2020",
        "Touche2020Decontaminated",
        "Touche2020-Fa",
        "Touche2020-Fa.v2",
        "Touche2020-NL",
        "Touche2020-PL",
        "Touche2020-VN",
        "ToxicConversationsClassification",
        "ToxicConversationsVNClassification",
        "TurHistQuadRetrieval",
        "TweetEmotionClassification",
        "TweetSentimentClassification",
        "TweetSentimentExtractionClassification",
        "TweetSentimentExtractionVNClassification",
        "UrduRomanSentimentClassification",
        "VALOR32KAT2VRetrieval",
        "VALOR32KT2VARetrieval",
        "VALOR32KT2VRetrieval",
        "VALOR32KV2TRetrieval",
        "VALOR32KVA2TRetrieval",
        "VALOR32KVT2ARetrieval",
        "VQA2IT2TRetrieval",
        "VaccinChatNLClassification",
        "VideoConPairClassification",
        "VideoRetrieval",
        "Vidore3ComputerScienceRetrieval.v2",
        "Vidore3EnergyRetrieval.v2",
        "Vidore3FinanceEnRetrieval.v2",
        "Vidore3FinanceFrRetrieval.v2",
        "Vidore3HrRetrieval.v2",
        "Vidore3IndustrialRetrieval.v2",
        "Vidore3TelecomRetrieval.v2",
        # Vidore3*Reranking.v2: some pages have no extracted text (as Vidore3*Retrieval.v2)
        "Vidore3ComputerScienceBGEm3Reranking.v2",
        "Vidore3ComputerScienceBM25sReranking.v2",
        "Vidore3ComputerScienceQwen3VLEmbedding2BReranking.v2",
        "Vidore3EnergyBGEm3Reranking.v2",
        "Vidore3EnergyBM25sReranking.v2",
        "Vidore3EnergyQwen3VLEmbedding2BReranking.v2",
        "Vidore3FinanceEnBGEm3Reranking.v2",
        "Vidore3FinanceEnBM25sReranking.v2",
        "Vidore3FinanceEnQwen3VLEmbedding2BReranking.v2",
        "Vidore3FinanceFrBGEm3Reranking.v2",
        "Vidore3FinanceFrBM25sReranking.v2",
        "Vidore3FinanceFrQwen3VLEmbedding2BReranking.v2",
        "Vidore3HrBGEm3Reranking.v2",
        "Vidore3HrBM25sReranking.v2",
        "Vidore3HrQwen3VLEmbedding2BReranking.v2",
        "Vidore3IndustrialBGEm3Reranking.v2",
        "Vidore3IndustrialBM25sReranking.v2",
        "Vidore3IndustrialQwen3VLEmbedding2BReranking.v2",
        "Vidore3TelecomBGEm3Reranking.v2",
        "Vidore3TelecomBM25sReranking.v2",
        "Vidore3TelecomQwen3VLEmbedding2BReranking.v2",
        "Vidore3ComputerScienceNemotron35Embed8BReranking.v2",
        "Vidore3EnergyNemotron35Embed8BReranking.v2",
        "Vidore3FinanceEnNemotron35Embed8BReranking.v2",
        "Vidore3FinanceFrNemotron35Embed8BReranking.v2",
        "Vidore3HrNemotron35Embed8BReranking.v2",
        "Vidore3IndustrialNemotron35Embed8BReranking.v2",
        "Vidore3TelecomNemotron35Embed8BReranking.v2",
        "VisualNewsI2TRetrieval",
        "VisualNewsT2IRetrieval",
        "VizWizIT2TRetrieval",
        "VoyageMMarcoReranking",
        "WITI2TRetrieval",  # official WIT includes valid short titles/proper names
        "WITT2IRetrieval",
        "WRIMEClassification",
        "WRIMEClassification.v2",
        "WebQAT2ITRetrieval",
        "WikiClusteringP2P",
        "WikiClusteringP2P.v2",
        "WinoGrande",
        "WisesightSentimentClassification",
        "WisesightSentimentClassification.v2",
        "MMAUProMiniAT2TReranking",  # original options include counts, single words and note names
        "MMAUProAT2TReranking",  # original options include counts, single words and note names
        "XModBenchAT2TReranking",
        "XModBenchIT2TReranking",
        "XGlueWPRReranking",
        "XM3600I2TRetrieval",  # official captions include one-character strings
        "XM3600T2IRetrieval",
        "XMarket",
        "XNLI",
        "XPQARetrieval",
        "YahooAnswersTopicsClassification",
        "YelpReviewFullClassification",
        "YueOpenriceReviewClassification",
        "mMARCO-NL",
        "BrightProBiologyRetrieval",
        "BrightProEarthScienceRetrieval",
        "BrightProEconomicsRetrieval",
        "BrightProPsychologyRetrieval",
        "BrightProRoboticsRetrieval",
        "BrightProStackoverflowRetrieval",
        "BrightProSustainableLivingRetrieval",
    ],
    "duplicate_text": [
        "OpenVideoSoundEffectVT2ARetrieval",  # the same request is made about different videos, every pair is unique
        "OpenVideoSameSubjectVT2VRetrieval",  # the same request is made about different videos, every pair is unique
        "SoundWikiQAAT2TRetrieval",  # the same question is asked about different recordings, every pair is unique
        "WikimediaLandmarkVehicleVT2IRetrieval",  # the same request is made about different videos, every pair is unique
        "PhotoWikiQAIT2TRetrieval",  # the same question is asked about different photos
        "ABOListingIT2ITRetrieval",  # different products share a short title, the photo and title pairs are unique
        "SkinLesionImageTextClassification",  # short notes about different photos can be the same
        "AfriMCQAIA2TEngRetrieval",  # each corpus is unique per language; options such as numbers and names recur across languages
        "AfriMCQAIA2TRetrieval",  # each corpus is unique per language; options such as numbers and names recur across languages
        "AfriMCQAIT2TRetrieval",  # options recur across languages, and the same written question is asked about different photographs
        "CRAGMMIT2TRetrieval",  # the same question is asked about different photos; every photo is unique
        "FSCOCOIT2IRetrieval",  # different sketches can have the same short description; every sketch is unique
        "GoogleSVQA2TRetrieval.v2",  # unique within a locale; the same sentences recur across locale subsets
        "GoogleSVQT2ARetrieval.v2",  # unique within a locale; the same sentences recur across locale subsets
        "HatefulMemesT2IRetrieval.v2",  # memes that share a caption are separate queries with the same answer
        "AfriHateClassification",
        "AfriSentiClassification",
        "AllegroReviews",
        "AlloprofReranking",
        "AmazonCounterfactualClassification",
        "AmazonReviewsClassification",
        "ArguAna",
        "ArguAnaDecontaminated",
        "ArguAna-NL",
        "ArguAna-NL.v2",
        "ArguAna-PL",
        "ArxivClassification",
        "ArxivClusteringP2P",
        "ArxivClusteringP2P.v2",
        "ArxivClusteringS2S",
        "AskUbuntuDupQuestions",
        "AskUbuntuDupQuestions-VN",
        "AudioCapsA2TRetrieval",
        "AudioCapsT2ARetrieval",
        "AudioSetStrongA2TRetrieval",
        "AudioSetStrongT2ARetrieval",
        "BLINKIT2IRetrieval",
        "BLINKIT2TRetrieval",
        "BSARDRetrieval.v2",
        "Banking77VNClassification",
        "BengaliHateSpeechClassification",
        "BengaliSentimentAnalysis",
        "BeytooteClustering",
        "BioVITAA2TReranking",  # genus-level text repeats across the species of a genus; the official candidate groups require one entry per species row
        "BioVITAI2TReranking",
        "BioVITAT2AReranking",
        "BioVITAT2IReranking",
        "BiorxivClusteringP2P",
        "BiorxivClusteringS2S",
        "BlurbsClusteringP2P",
        "BlurbsClusteringS2S",
        "BlurbsClusteringS2S.v2",
        "BuiltBenchClusteringP2P",
        "BuiltBenchClusteringS2S",
        "BuiltBenchReranking",
        "CASTELLAAMRRetrieval",
        "CMUArcticA2TRetrieval",
        "CMUArcticT2ARetrieval",
        "CMedQAv1-reranking",
        "CMedQAv2-reranking",
        "ClimateFEVER.v2",
        "ClothoMomentRetrieval",  # same instruction with different audio
        "ClusTREC-Covid",
        "CodeFeedbackST",
        "CodeSearchNetCCRetrieval",
        "CodeSearchNetRetrieval",
        "CodeTransOceanDL",
        "ColDeRReranking",  # controlled document pairs intentionally reuse text
        "ConViSBenchVT2VReranking",  # the query text is one of four concept names, each paired with a different anchor video
        "Core17InstructionRetrieval",
        "CosQA",
        "CrisisMMDHumanitarianClassification",  # one tweet can pair with several separately annotated images
        "CrisisMMDInformativeClassification",  # one tweet can pair with several separately annotated images
        "CzechProductReviewSentimentClassification",
        "CzechSoMeSentimentClassification",
        "DKHateClassification",
        "DS1000Retrieval",
        "DalajClassification",
        "DanishPoliticalCommentsClassification",
        "DanRAGT2ITRetrieval",  # repeated page text is present in the source benchmark
        "DeepSentiPers",
        "EDIRIT2IRetrieval",
        "EDIST2ITRetrieval",
        "ESCIReranking",
        "EmitClassification",
        "EmoVDBA2TRetrieval",
        "EmoVDBT2ARetrieval",
        "EncyclopediaVQAIT2ITRetrieval",
        "EuroPIRQRetrieval",
        "FEVER",
        "FEVER-NL",
        "FEVER-VN",
        "FaithDial",
        "FiQA2018-VN",
        "FilipinoHateSpeechClassification",
        "FrenchBookReviews",
        "FrenkEnClassification",
        "FrenkHrClassification",
        "GigaSpeechA2TRetrieval",
        "GigaSpeechT2ARetrieval",
        "HebrewSentimentAnalysis",
        "HiFiTTSA2TRetrieval",
        "HiFiTTST2ARetrieval",
        "HinDialectClassification",
        "HumanConceptsClustering",  # small, fixed vocabulary of concept words repeats across categories
        "HumanConceptsClustering.v2",
        "ICIRIT2IRetrieval",  # one modification text is applied to many instances; every (image, text) query is unique
        "ICIRMiniIT2IRetrieval",  # same as ICIRIT2IRetrieval
        "IFIRNFCorpus",
        "IFIRScifact",
        "IFlyTek",
        "INSPIREExpressoAT2ARetrieval",  # instructions recur across distinct reference recordings
        "ImageNameIT2ARetrieval",  # the question only names the language; every (image, text) query is unique
        "IndicNLPNewsClassification",
        "IndonesianMongabayConservationClassification",
        "InfoSeekIT2ITRetrieval",
        "InfoSeekIT2TRetrieval",
        "JDReview",
        "JQaRAReranking",
        "JaCWIRReranking",
        "JaCWIRRetrieval",
        "JaCWIRRetrievalLite",
        "JaGovFaqsRetrieval",
        "KinNewsClassification",
        "KorFin",
        "KurdishSentimentClassification",
        "LASSA2TRetrieval",
        "LASST2ARetrieval",
        "LLaVAIT2TRetrieval",
        "LanguageClassification",
        "LegalQANLRetrieval",
        "LoTTE",
        "LocBenchRR",
        "MACSA2TRetrieval",
        "MACST2ARetrieval",
        "MAUDLegalBenchClassification",
        "MIPRIT2ITRetrieval",  # the same question is asked about different photos; every (photo, question) pair is unique
        "MIRACLReranking",
        "MIRACLRetrieval",
        "MIRACLRetrievalHardNegatives",
        "MIRACLRetrievalHardNegatives.v2",
        "MKQARetrieval",
        "MLQARetrieval",
        "MLSUMClusteringP2P",
        "MLSUMClusteringS2S",
        "MLSUMClusteringS2S.v2",
        "MMARAT2TReranking",  # generic questions such as "What is being done?" are asked about different clips
        "MMVUVideoCentricQA",
        "MMarcoReranking",
        "MSMARCOv2",
        "MTOPDomainClassification",
        "MTOPDomainVNClassification",
        "MTOPIntentClassification",
        "MTOPIntentVNClassification",
        "MVLSIBSent2Img",  # k=1 repeats sentences across candidate sets
        "MalayalamNewsClassification",
        "MasakhaNEWSClassification",
        "MassiveIntentClassification",
        "MassiveIntentVNClassification",
        "MassiveScenarioClassification",
        "MassiveScenarioVNClassification",
        "MedicalQARetrieval",
        "MedrxivClusteringP2P",
        "MedrxivClusteringP2P.v2",
        "MedrxivClusteringS2S",
        "MedrxivClusteringS2S.v2",
        "MindSmallReranking",  # num_documents is a flattened per-query candidate pool; the same article legitimately appears across many queries
        "MintakaRetrieval",
        "MoisesDBStemCategoryAT2ARetrieval",  # query text is the stem's category (11), paired with a different song mix
        "MoisesDBStemInstrumentAT2ARetrieval",  # query text is the stem's instrument (38), paired with a different song mix
        "MomentSeekerT2VEventLevelFullVideoRetrieval",  # MomentSeeker same question text asked about different target videos
        "MomentSeekerT2VEventLevelReranking",  # MomentSeeker same question text asked about different target videos
        "MomentSeekerTV2VEventLevelFullVideoRetrieval",  # MomentSeeker same question text asked about different target videos
        "MomentSeekerTV2VEventLevelReranking",  # MomentSeeker same question text asked about different target videos
        "Moroco",
        "MultiSWEbenchRR",
        "MultilingualNanoDBPediaRetrieval",
        "MultilingualNanoNFCorpusRetrieval",
        "MultilingualNanoNQRetrieval",
        "MultilingualNanoQuoraRetrieval",
        "MultilingualNanoSCIDOCSRetrieval",
        "MultilingualNanoTouche2020Retrieval",
        "MultilingualSentiment",
        "MultilingualSentimentClassification",
        "NFCorpus",
        "NFCorpusDecontaminated",
        "NFCorpus-Fa",
        "NFCorpus-NL",
        "NFCorpus-NL.v2",
        "NFCorpus-PL",
        "NQTablesRetrieval",  # repeated source question text is retained under its original IDs
        "NaijaSenti",
        "NanoFEVER-VN",
        "NanoNFCorpusRetrieval",
        "NanoNQRetrieval",
        "NanoSCIDOCSRetrieval",
        "NanoTouche2020Retrieval",
        "NevIR",
        "NordicLangClassification",
        "OKVQAIT2TRetrieval",
        "OVENIT2ITRetrieval",
        "OVENIT2TRetrieval",
        "OnlineStoreReviewSentimentClassification",
        "OpenTenderRetrieval",
        "PIQA",
        "PerShopDomainClassification",
        "PerShopIntentClassification",
        "PlscClusteringP2P",
        "PlscClusteringP2P.v2",
        "PlscClusteringS2S",
        "PlscClusteringS2S.v2",
        "Quora-NL",
        "Quora-PL",
        "Quora-PLHardNegatives",
        "QuoraRetrieval-Fa.v2",
        "R2MEDBiologyRetrieval",
        "RedditClustering",
        "RedditClustering-VN",
        "RedditClustering.v2",
        "RedditClusteringP2P",
        "RedditClusteringP2P-VN",
        "RedditClusteringP2P.v2",
        "RomanianSentimentClassification",
        "RuBQReranking",
        "RuNLUIntentClassification",
        "SDSEyeProtectionClassification",
        "SDSGlovesClassification",
        "SIQA",
        # each example keeps its own full repository snapshot, so files shared across snapshots repeat
        "SWEBenchLiveRetrieval",
        "SWEBenchPlusPlusRetrieval",
        "SWEPolyBenchRR",
        "SWEPolyBenchRetrieval",
        "SWEbenchCodeRetrieval",
        "SWEbenchLiteRR",
        "SWEbenchMultilingualRR",
        "SWEbenchVerifiedRR",
        "ScandiSentClassification",
        "SciDocsRR-VN",
        "SentiRuEval2016",
        "SentimentDKSF",
        "SinhalaNewsClassification",
        "SlovakHateSpeechClassification",
        "SouthAfricanLangClassification",
        "SpanishNewsClusteringP2P",
        "SpanishPassageRetrievalS2P",
        "SpanishPassageRetrievalS2S",
        "SpartQA",
        "SpeechEditAcousticRetrieval",  # repeated instruction for speech edit
        "SpokenNameAT2IRetrieval",  # the request only names the kind of picture; every (audio, text) query is unique
        "SpokenSQuADT2ARetrieval",
        "SpokenTranslationAT2ARetrieval",  # the question only names the language; every (audio, text) query is unique
        "StackExchangeClustering",
        "StackExchangeClustering-VN",
        "StackExchangeClusteringP2P",
        "StackExchangeClusteringP2P-VN",
        "StackExchangeClusteringP2P.v2",
        "StackOverflowDupQuestions",
        "StackOverflowDupQuestions-VN",
        "StatcanDialogueDatasetRetrieval",
        "SwahiliNewsClassification",
        "SwedishSentimentClassification",
        "SwednClusteringS2S",
        "SwednRetrieval",
        "SwingBenchRetrieval",  # per-example repository snapshots, as SWEBench*Retrieval above
        "SwissJudgementClassification",
        "SyntecReranking",
        "SyntheticText2SQL",
        "T2Reranking",
        "TNews",
        "TRECCOVID-Fa.v2",
        "TRECCOVID-PL",
        "TamilNewsClassification",
        "TenKGnadClusteringP2P",
        "TenKGnadClusteringS2S",
        "ToolRetrieval",
        "ToolRetrievalInstruction",
        "Touche2020-VN",
        "ToxicChatClassification",
        "TurkicClassification",
        "TweetSarcasmClassification",
        "TweetSentimentExtractionVNClassification",
        "TwentyNewsgroupsClustering",
        "TwentyNewsgroupsClustering-VN",
        "TwentyNewsgroupsClustering.v2",
        "UrbanSound8KA2TRetrieval",
        "UrbanSound8KT2ARetrieval",
        "VABBRetrieval",
        "VQA2IT2TRetrieval",
        # Vidore3*Reranking.v2: corpus is shared across the 6 language subsets, and some pages have no extracted text
        "Vidore3ComputerScienceBGEm3Reranking.v2",
        "Vidore3ComputerScienceBM25sReranking.v2",
        "Vidore3ComputerScienceQwen3VLEmbedding2BReranking.v2",
        "Vidore3EnergyBGEm3Reranking.v2",
        "Vidore3EnergyBM25sReranking.v2",
        "Vidore3EnergyQwen3VLEmbedding2BReranking.v2",
        "Vidore3FinanceEnBGEm3Reranking.v2",
        "Vidore3FinanceEnBM25sReranking.v2",
        "Vidore3FinanceEnQwen3VLEmbedding2BReranking.v2",
        "Vidore3FinanceFrBGEm3Reranking.v2",
        "Vidore3FinanceFrBM25sReranking.v2",
        "Vidore3FinanceFrQwen3VLEmbedding2BReranking.v2",
        "Vidore3HrBGEm3Reranking.v2",
        "Vidore3HrBM25sReranking.v2",
        "Vidore3HrQwen3VLEmbedding2BReranking.v2",
        "Vidore3IndustrialBGEm3Reranking.v2",
        "Vidore3IndustrialBM25sReranking.v2",
        "Vidore3IndustrialQwen3VLEmbedding2BReranking.v2",
        "Vidore3NuclearBGEm3Reranking.v2",
        "Vidore3NuclearBM25sReranking.v2",
        "Vidore3NuclearQwen3VLEmbedding2BReranking.v2",
        "Vidore3PharmaceuticalsBGEm3Reranking.v2",
        "Vidore3PharmaceuticalsBM25sReranking.v2",
        "Vidore3PharmaceuticalsQwen3VLEmbedding2BReranking.v2",
        "Vidore3PhysicsBGEm3Reranking.v2",
        "Vidore3PhysicsBM25sReranking.v2",
        "Vidore3PhysicsQwen3VLEmbedding2BReranking.v2",
        "Vidore3TelecomBGEm3Reranking.v2",
        "Vidore3TelecomBM25sReranking.v2",
        "Vidore3TelecomQwen3VLEmbedding2BReranking.v2",
        "Vidore3ComputerScienceNemotron35Embed8BReranking.v2",
        "Vidore3EnergyNemotron35Embed8BReranking.v2",
        "Vidore3FinanceEnNemotron35Embed8BReranking.v2",
        "Vidore3FinanceFrNemotron35Embed8BReranking.v2",
        "Vidore3HrNemotron35Embed8BReranking.v2",
        "Vidore3IndustrialNemotron35Embed8BReranking.v2",
        "Vidore3NuclearNemotron35Embed8BReranking.v2",
        "Vidore3PharmaceuticalsNemotron35Embed8BReranking.v2",
        "Vidore3PhysicsNemotron35Embed8BReranking.v2",
        "Vidore3TelecomNemotron35Embed8BReranking.v2",
        "VizWizIT2TRetrieval",
        "VoyageMMarcoReranking",
        "WebFAQRetrieval",
        "WebLINXCandidatesReranking",
        "WebQAT2ITRetrieval",
        "WebVidCoVRIT2VRetrieval",
        "WikiClusteringP2P",
        "WikiClusteringP2P.v2",
        "WikiSQLRetrieval",
        "WITI2TRetrieval",  # distinct WIT records can share the same caption
        "WITT2IRetrieval",  # same WIT records, text on the query side
        "WikiVideoQAMiniVT2TRetrieval",  # the same question is asked about different videos; every video is unique
        "XM3600I2TRetrieval",  # captions are intentionally preserved verbatim
        "XM3600T2IRetrieval",
        "XMarket",
        "MMAUProMiniAT2TReranking",  # short options and generic question wordings recur across distinct clips
        "MMAUProAT2TReranking",  # short options and generic question wordings recur across distinct clips
        "XModBenchAT2IReranking",
        "XModBenchAT2TReranking",
        "XModBenchAT2VReranking",
        "XModBenchIT2AReranking",
        "XModBenchIT2TReranking",
        "XModBenchT2AReranking",
        "XModBenchT2IReranking",
        "XModBenchT2VReranking",
        "XModBenchVT2AReranking",
        "XModBenchVT2TReranking",
        "XPQARetrieval",
        "YahooAnswersTopicsClassification",
        "YueOpenriceReviewClassification",
        "ZacLegalTextRetrieval",
        "BrightProBiologyRetrieval",
        "BrightProEarthScienceRetrieval",
        "BrightProEconomicsRetrieval",
        "BrightProPsychologyRetrieval",
        "BrightProRoboticsRetrieval",
        "BrightProStackoverflowRetrieval",
        "BrightProSustainableLivingRetrieval",
    ],
    "train_test_leakage": [
        "AVEDatasetClassification",
        "AVEDatasetVideoClassification",
        "AfriHateClassification",
        "AfriSentiClassification",
        "AllegroReviews",
        "AmazonCounterfactualClassification",
        "AmazonPolarityVNClassification",
        "AmazonReviewsClassification",
        "AmazonReviewsVNClassification",
        "ArxivClassification",
        "AudioSet",
        "Banking77VNClassification",
        "BengaliDocumentClassification",
        "BrazilianToxicTweetsClassification",
        "CBD",
        "CEDRClassification",
        "CSFDCZMovieReviewSentimentClassification",
        "CSFDSKMovieReviewSentimentClassification",
        "CataloniaTweetClassification",
        "CzechProductReviewSentimentClassification",
        "CzechSoMeSentimentClassification",
        "DKHateClassification",
        "DalajClassification",
        "Ddisco",
        "DeepSentiPers",
        "DutchGovernmentBiasClassification",
        "DutchNewsArticlesClassification",
        "EmitClassification",
        "EmotionClassification",
        "EmotionVNClassification",
        "EstonianValenceClassification",
        "FilipinoHateSpeechClassification",
        "FinToxicityClassification",
        "FrenkEnClassification",
        "FrenkHrClassification",
        "FrenkSlClassification",
        "GujaratiNewsClassification",
        "HMDB51Classification",
        "HUMEToxicConversationsClassification",
        "HebrewSentimentAnalysis",
        "HinDialectClassification",
        "IFlyTek",
        "IFlyTek.v2",
        "ImdbClassification",
        "ImdbVNClassification",
        "IndicLangClassification",
        "IndicNLPNewsClassification",
        "InjongoIntent",
        "JDReview",
        "JapaneseSentimentClassification",
        "JavaneseIMDBClassification",
        "KinNewsClassification",
        "KorHateSpeechMLClassification",
        "KurdishSentimentClassification",
        "LanguageClassification",
        "MAUDLegalBenchClassification",
        "MTOPDomainClassification",
        "MTOPDomainVNClassification",
        "MTOPIntentClassification",
        "MTOPIntentVNClassification",
        "MacedonianTweetSentimentClassification",
        "MalayalamNewsClassification",
        "MarathiNewsClassification",
        "MasakhaNEWSClassification",
        "MassiveIntentClassification",
        "MassiveIntentVNClassification",
        "MassiveScenarioClassification",
        "MassiveScenarioVNClassification",
        "Moroco",
        "MovieReviewSentimentClassification",
        "MovieReviewSentimentClassification.v2",
        "MultiHateClassification",
        "MultilingualSentiment",
        "MultilingualSentiment.v2",
        "MultilingualSentimentClassification",
        "NLPTwitterAnalysisClassification",
        "NaijaSenti",
        "NoRecClassification",
        "NordicLangClassification",
        "NorwegianParliamentClassification",
        "NorwegianParliamentClassification.v2",
        "NusaParagraphEmotionClassification",
        "NusaParagraphTopicClassification",
        "OPP115DataSecurityLegalBenchClassification",
        "OPP115DoNotTrackLegalBenchClassification",
        "OPP115UserChoiceControlLegalBenchClassification",
        "OdiaNewsClassification",
        "OpenTenderClassification",
        "PatentClassification",
        "PerShopDomainClassification",
        "PerShopIntentClassification",
        "PersianTextEmotion",
        "RomanianReviewsSentiment",
        "RomanianSentimentClassification",
        "RuNLUIntentClassification",
        "RuSciBenchCoreRiscClassification",
        "RuSciBenchGRNTIClassification.v2",
        "SDSEyeProtectionClassification",
        "SDSGlovesClassification",
        "SIB200Classification",
        "SIB200Classification.v2",
        "SIDClassification",
        "ScandiSentClassification",
        "SentiRuEval2016",
        "SentimentDKSF",
        "SlovakHateSpeechClassification",
        "SlovakMovieReviewSentimentClassification",
        "SouthAfricanLangClassification",
        "SwedishSentimentClassification",
        "SwedishSentimentClassification.v2",
        "SwissJudgementClassification",
        "SynPerTextToneClassification",
        "SynPerTextToneClassification.v3",
        "TNews",
        "TNews.v2",
        "TamilNewsClassification",
        "TeluguAndhraJyotiNewsClassification",
        "TenKGnadClassification",
        "ToxicChatClassification",
        "ToxicConversationsClassification",
        "ToxicConversationsVNClassification",
        "TweetSarcasmClassification",
        "TweetSentimentExtractionVNClassification",
        "UkrFormalityClassification",
        "VABBMultiLabelClassification",
        "VABBMultiLabelClassification.v2",
        "VaccinChatNLClassification",
        "WRIMEClassification",
        "Waimai",
        "WikipediaBioMetChemClassification",
        "WikipediaChemFieldsClassification",
        "WikipediaCrystallographyAnalyticalClassification",
        "WikipediaTheoreticalAppliedClassification",
        "WisesightSentimentClassification",
        "YahooAnswersTopicsClassification",
        "YueOpenriceReviewClassification",
    ],
    "duplicate_image": [
        "AfriMCQAIA2TEngRetrieval",  # several questions are asked about one photograph by design
        "AfriMCQAIA2TRetrieval",  # several questions are asked about one photograph by design
        "AfriMCQAIT2TRetrieval",  # several questions are asked about one photograph by design
        "BioVITAA2IReranking",  # the species and genus subsets share one image index, so the cross-subset aggregate counts each image twice
        "BioVITAI2AReranking",
        "BioVITAI2TReranking",
        "BioVITAT2IReranking",
        "CIRRIT2IRetrieval",
        "EDIRIT2IRetrieval",
        "EDIST2ITRetrieval",
        "EncyclopediaVQAIT2ITRetrieval",
        "FER2013",  # documented to contain duplicate/near-duplicate images
        "FER2013ZeroShot",  # documented to contain duplicate/near-duplicate images
        "FORBI2IRetrieval",  # fingerprint corpus contains near-duplicate captures of the same print
        "FORBI2IRetrieval.v2",  # same corpus as v1
        "FashionIQIT2IRetrieval",
        "GLAMI1MI2TRetrieval",
        "GLAMI1MT2IRetrieval",  # images recur across language subsets
        "ICIRIT2IRetrieval",  # a query image is paired with several texts, and the release shares identical hard negatives between instances
        "ICIRMiniIT2IRetrieval",  # a query image is paired with several texts, as in ICIRIT2IRetrieval
        "ImageCoDeT2IRetrieval",
        "ImageCoDeT2IRetrieval.v2",
        "ImageNameIT2ARetrieval",  # a photo is asked about in several languages
        "InfoSeekIT2ITRetrieval",
        "InfoSeekIT2TRetrieval",
        "LLaVAIT2TRetrieval",
        "MIPRIT2ITRetrieval",  # several questions are asked about the same photo; every (photo, question) pair is unique
        "MIPRMiniIT2ITRetrieval",  # several questions are asked about the same photo, as in MIPRIT2ITRetrieval
        "MVLSIBSent2Img",  # all languages share the same 70 images
        "MMLongBenchDocRetrieval",  # official corpus contains repeated rendered pages; preserve IDs to match qrels
        "MomentSeekerTI2VEventLevelFullVideoRetrieval",  # MomentSeeker same reference image reused for different questions
        "MomentSeekerTI2VEventLevelReranking",  # MomentSeeker same reference image reused for different questions
        "MomentSeekerTI2VGlobalLevelFullVideoRetrieval",  # MomentSeeker same reference image reused for different questions
        "MomentSeekerTI2VGlobalLevelReranking",  # MomentSeeker same reference image reused for different questions
        "MomentSeekerTI2VObjectLevelFullVideoRetrieval",  # MomentSeeker same reference image reused for different questions
        "MomentSeekerTI2VObjectLevelReranking",  # MomentSeeker same reference image reused for different questions
        "MomentSeekerTI2VRetrieval",
        "Multi30kI2TRetrieval",  # same 1k images are shared across the four language subsets by design
        "Multi30kT2IRetrieval",  # same 1k images are shared across the four language subsets by design
        "OVENIT2ITRetrieval",
        "PatchCamelyon",  # adjacent, overlapping WSI patches are inherent to the source data
        "PatchCamelyonZeroShot",  # adjacent, overlapping WSI patches are inherent to the source data
        "RParisEasyI2IRetrieval",
        "RParisHardI2IRetrieval",
        "RParisMediumI2IRetrieval",
        "ReMuQIT2TRetrieval",
        "RealMMRAGFinSlidesRetrieval",
        "RealMMRAGFinSlidesRetrieval.v2",
        "SOPI2IRetrieval",
        "SoundingEarthA2IRetrieval",
        "SoundingEarthI2ARetrieval",
        "VQA2IT2TRetrieval",
        # Vidore3*Reranking.v2: corpus is shared across the 6 language subsets
        "Vidore3ComputerScienceBGEm3Reranking.v2",
        "Vidore3ComputerScienceBM25sReranking.v2",
        "Vidore3ComputerScienceQwen3VLEmbedding2BReranking.v2",
        "Vidore3EnergyBGEm3Reranking.v2",
        "Vidore3EnergyBM25sReranking.v2",
        "Vidore3EnergyQwen3VLEmbedding2BReranking.v2",
        "Vidore3FinanceEnBGEm3Reranking.v2",
        "Vidore3FinanceEnBM25sReranking.v2",
        "Vidore3FinanceEnQwen3VLEmbedding2BReranking.v2",
        "Vidore3FinanceFrBGEm3Reranking.v2",
        "Vidore3FinanceFrBM25sReranking.v2",
        "Vidore3FinanceFrQwen3VLEmbedding2BReranking.v2",
        "Vidore3HrBGEm3Reranking.v2",
        "Vidore3HrBM25sReranking.v2",
        "Vidore3HrQwen3VLEmbedding2BReranking.v2",
        "Vidore3IndustrialBGEm3Reranking.v2",
        "Vidore3IndustrialBM25sReranking.v2",
        "Vidore3IndustrialQwen3VLEmbedding2BReranking.v2",
        "Vidore3NuclearBGEm3Reranking.v2",
        "Vidore3NuclearBM25sReranking.v2",
        "Vidore3NuclearQwen3VLEmbedding2BReranking.v2",
        "Vidore3PharmaceuticalsBGEm3Reranking.v2",
        "Vidore3PharmaceuticalsBM25sReranking.v2",
        "Vidore3PharmaceuticalsQwen3VLEmbedding2BReranking.v2",
        "Vidore3PhysicsBGEm3Reranking.v2",
        "Vidore3PhysicsBM25sReranking.v2",
        "Vidore3PhysicsQwen3VLEmbedding2BReranking.v2",
        "Vidore3TelecomBGEm3Reranking.v2",
        "Vidore3TelecomBM25sReranking.v2",
        "Vidore3TelecomQwen3VLEmbedding2BReranking.v2",
        "Vidore3ComputerScienceNemotron35Embed8BReranking.v2",
        "Vidore3EnergyNemotron35Embed8BReranking.v2",
        "Vidore3FinanceEnNemotron35Embed8BReranking.v2",
        "Vidore3FinanceFrNemotron35Embed8BReranking.v2",
        "Vidore3HrNemotron35Embed8BReranking.v2",
        "Vidore3IndustrialNemotron35Embed8BReranking.v2",
        "Vidore3NuclearNemotron35Embed8BReranking.v2",
        "Vidore3PharmaceuticalsNemotron35Embed8BReranking.v2",
        "Vidore3PhysicsNemotron35Embed8BReranking.v2",
        "Vidore3TelecomNemotron35Embed8BReranking.v2",
        "WebQAT2ITRetrieval",
        "WebVidCoVRIT2VRetrieval",
        "WITI2TRetrieval",  # images can recur across WIT records and languages
        "WITT2IRetrieval",  # same WIT records, images on the document side
        "XFlickr30kCoI2TRetrieval",  # the same image corpus is reused across languages
        "XFlickr30kCoT2IRetrieval",
        "XM3600I2TRetrieval",  # the same image corpus is reused across languages
        "XM3600T2IRetrieval",
        "XModBenchAT2IReranking",
        "XModBenchIT2AReranking",
        "XModBenchIT2TReranking",
        "XModBenchT2IReranking",
    ],
    "duplicate_pairs": [
        "BibleNLPBitextMining",
        "CREMADPairClassification",  # pairs constructed combinatorially from a small pool of audio clips
        "DiaBlaBitextMining",
        "ESC50PairClassification",  # pairs constructed combinatorially from a small pool of audio clips
        "FalseFriendsGermanEnglish",
        "LinceMTBitextMining",
        "OpusSlovakEnglishBitextMining",  # OPUS-100's subtitle/legal-document mix naturally repeats short common phrases
        "ParsinluEntail",
        "Query2Query",
        "RUParaPhraserSTS",
        "SICK-R-VN",
        "SICKFr",
        "StakeholderGrounding",  # statements recur across arrangements
        "STS12",
        "STS14",
        "STS22",
        "STS22.v2",
        "TwitterURLCorpus",
        "TwitterURLCorpus-VN",
        "VocalSoundPairClassification",  # pairs constructed combinatorially from a small pool of audio clips
        "VoxPopuliAccentPairClassification",  # pairs constructed combinatorially from a small pool of audio clips
    ],
    "duplicate_audio": [
        "SoundWikiQAAT2TRetrieval",  # 23 recordings are used for two or three questions
        "AfriMCQAIA2TRetrieval",  # one Sesotho recording asks the same question about two different photographs
        "ACMComposedAudioRetrieval",  # composed audio retrieval naturally reuses source audios with different query instructions
        "ACMComposedAudioRetrieval.v2",  # same queries as v1
        "AmbientAcousticContext",
        "AmbientAcousticContextClustering",
        "BioVITAA2IReranking",  # the species and genus subsets share one audio index, so the cross-subset aggregate counts each clip twice
        "BioVITAA2TReranking",
        "BioVITAI2AReranking",
        "BioVITAT2AReranking",
        "ClothoMomentRetrieval",  # same audio with different instruction
        "CLDAT2ARetrieval",
        "FSD2019Kaggle",
        "FSD2019Kaggle.v2",
        "GTZANGenre",  # repeated short clips sampled from the same tracks
        "GTZANGenreClustering",  # repeated short clips sampled from the same tracks
        "INSPIREExpressoAT2ARetrieval",  # each reference recording has four different instructions
        "Kinetics400VA",  # multiple clips can share the same soundtrack/source video
        "Kinetics400VAZeroShot",
        "Kinetics600VA",
        "Kinetics600VAZeroShot",
        "Kinetics700VA",
        "Kinetics700VAZeroShot",
        "MMAUProMiniAT2TReranking",  # the source asks several distinct questions about some clips
        "MMAUProAT2TReranking",  # the source asks several distinct questions about some clips
        "NSynth",  # repeated notes across instrument/pitch/velocity combinations
        "NSynthInstrumentFamilyClustering",  # same upstream duplicate notes as NSynth
        "SpeechCommands",  # many repeated recordings of the same short command word
        "SpeechCommandsZeroshotv0.01",
        "SpeechCommandsZeroshotv0.02",
        "SpokenNameAT2IRetrieval",  # a recording is asked about with two requests
        "SpokenTranslationAT2ARetrieval",  # 16 recordings are asked about with two target languages
        "StanfordI2VRetrieval",  # official manifest contains repeated video+audio clips
        "VCDBCoreAudioVideoRetrieval",  # distinct copied videos can have identical soundtracks
        "VCDBCoreMiniAudioVideoRetrieval",  # distinct copied videos can have identical soundtracks
        "WorldSenseAudioVideoClassification",  # multiple QA rows share the same underlying video/audio
        "WorldSenseAudioVideoZeroShot",
        "XModBenchAT2IReranking",
        "XModBenchAT2TReranking",
        "XModBenchAT2VReranking",
        "XModBenchIT2AReranking",
        "XModBenchT2AReranking",
        "XModBenchVT2AReranking",
    ],
    "duplicate_video": [
        "OpenVideoSoundEffectVT2ARetrieval",  # several requests about one video
        "OpenVideoSameSubjectVT2VRetrieval",  # several requests about one video
        "WikimediaLandmarkVehicleVT2IRetrieval",  # up to six different requests about one video
        "ChinaOpenT2VRetrieval",  # same 1,092 videos evaluated once per language subset (zho-Hans/eng-Latn)
        "ChinaOpenV2TRetrieval",  # same 1,092 videos evaluated once per language subset (zho-Hans/eng-Latn)
        "ConViSBenchVT2VReranking",  # each anchor video is queried once per concept
        "DenseWebVidCoVRVT2VRetrieval",  # multiple rows have same video with different instruction
        "InsAVE80KVT2VRetrieval",  # reverse couples re-release the same clip under two names
        "MMVUVideoCentricQA",
        "MomentSeekerTV2VEventLevelFullVideoRetrieval",  # MomentSeeker same reference clip reused for different questions
        "MomentSeekerTV2VEventLevelReranking",  # MomentSeeker same reference clip reused for different questions
        "MomentSeekerTV2VGlobalLevelFullVideoRetrieval",  # MomentSeeker same reference clip reused for different questions
        "MomentSeekerTV2VGlobalLevelReranking",  # MomentSeeker same reference clip reused for different questions
        "MomentSeekerTV2VRetrieval",
        "OmniCVRVT2VRetrieval",  # multiple rows reuse the same source video with different modification instructions
        "StanfordI2VRetrieval",  # official 3,401-ID manifest contains 3,325 unique video contents
        "StanfordI2VVisualRetrieval",  # same official manifest as StanfordI2VRetrieval
        "VCDBCoreMiniAudioVideoRetrieval",  # copy detection: some copies have the same frames
        "WorldSenseAudioVideoClassification",  # multiple QA rows share the same underlying video/audio
        "WorldSenseAudioVideoZeroShot",
        "WorldSenseVideoClassification",  # multiple QA rows share the same underlying video/audio
        "WorldSenseVideoZeroShot",
        "XModBenchAT2VReranking",
        "XModBenchT2VReranking",
        "XModBenchVT2AReranking",
        "XModBenchVT2TReranking",
    ],
    # ViDoRe reranks the retriever's top 50 pages, which can miss some or all relevant pages.
    "zero_relevant_docs_in_top_ranked": [
        "Vidore3ComputerScienceBGEm3Reranking.v2",
        "Vidore3ComputerScienceBM25sReranking.v2",
        "Vidore3EnergyBM25sReranking.v2",
        "Vidore3FinanceEnBM25sReranking.v2",
        "Vidore3FinanceFrBM25sReranking.v2",
        "Vidore3HrBM25sReranking.v2",
        "Vidore3IndustrialBM25sReranking.v2",
        "Vidore3NuclearBM25sReranking.v2",
        "Vidore3PharmaceuticalsBM25sReranking.v2",
        "Vidore3PhysicsBM25sReranking.v2",
        "Vidore3TelecomBM25sReranking.v2",
    ],
    "missing_relevant_docs_in_top_ranked": [
        "Vidore3ComputerScienceBGEm3Reranking.v2",
        "Vidore3ComputerScienceBM25sReranking.v2",
        "Vidore3EnergyBM25sReranking.v2",
        "Vidore3FinanceEnBM25sReranking.v2",
        "Vidore3FinanceFrBM25sReranking.v2",
        "Vidore3HrBM25sReranking.v2",
        "Vidore3IndustrialBM25sReranking.v2",
        "Vidore3NuclearBM25sReranking.v2",
        "Vidore3PharmaceuticalsBM25sReranking.v2",
        "Vidore3PhysicsBM25sReranking.v2",
        "Vidore3TelecomBM25sReranking.v2",
    ],
    "missing_qrel_corpus_ids": [
        "ArguAna",  # 5 missing qrel document IDs
        "ArguAnaDecontaminated",  # 5 missing qrel document IDs (inherited from ArguAna)
        "InfoSeekIT2TRetrieval",  # qrels/corpus pool mismatch
        "NQTablesRetrieval",  # one original test qrel points to a table absent from the corpus
        "OVENIT2ITRetrieval",  # qrels/corpus pool mismatch
        "OVENIT2TRetrieval",  # qrels/corpus pool mismatch
    ],
    "missing_qrel_query_ids": [
        # Vidore3*Reranking.v2: qrels of each language subset also contain the queries of the other languages (as Vidore3*Retrieval.v2)
        "Vidore3ComputerScienceBGEm3Reranking.v2",
        "Vidore3ComputerScienceBM25sReranking.v2",
        "Vidore3ComputerScienceQwen3VLEmbedding2BReranking.v2",
        "Vidore3EnergyBGEm3Reranking.v2",
        "Vidore3EnergyBM25sReranking.v2",
        "Vidore3EnergyQwen3VLEmbedding2BReranking.v2",
        "Vidore3FinanceEnBGEm3Reranking.v2",
        "Vidore3FinanceEnBM25sReranking.v2",
        "Vidore3FinanceEnQwen3VLEmbedding2BReranking.v2",
        "Vidore3FinanceFrBGEm3Reranking.v2",
        "Vidore3FinanceFrBM25sReranking.v2",
        "Vidore3FinanceFrQwen3VLEmbedding2BReranking.v2",
        "Vidore3HrBGEm3Reranking.v2",
        "Vidore3HrBM25sReranking.v2",
        "Vidore3HrQwen3VLEmbedding2BReranking.v2",
        "Vidore3IndustrialBGEm3Reranking.v2",
        "Vidore3IndustrialBM25sReranking.v2",
        "Vidore3IndustrialQwen3VLEmbedding2BReranking.v2",
        "Vidore3NuclearBGEm3Reranking.v2",
        "Vidore3NuclearBM25sReranking.v2",
        "Vidore3NuclearQwen3VLEmbedding2BReranking.v2",
        "Vidore3PharmaceuticalsBGEm3Reranking.v2",
        "Vidore3PharmaceuticalsBM25sReranking.v2",
        "Vidore3PharmaceuticalsQwen3VLEmbedding2BReranking.v2",
        "Vidore3PhysicsBGEm3Reranking.v2",
        "Vidore3PhysicsBM25sReranking.v2",
        "Vidore3PhysicsQwen3VLEmbedding2BReranking.v2",
        "Vidore3TelecomBGEm3Reranking.v2",
        "Vidore3TelecomBM25sReranking.v2",
        "Vidore3TelecomQwen3VLEmbedding2BReranking.v2",
        "Vidore3ComputerScienceNemotron35Embed8BReranking.v2",
        "Vidore3EnergyNemotron35Embed8BReranking.v2",
        "Vidore3FinanceEnNemotron35Embed8BReranking.v2",
        "Vidore3FinanceFrNemotron35Embed8BReranking.v2",
        "Vidore3HrNemotron35Embed8BReranking.v2",
        "Vidore3IndustrialNemotron35Embed8BReranking.v2",
        "Vidore3NuclearNemotron35Embed8BReranking.v2",
        "Vidore3PharmaceuticalsNemotron35Embed8BReranking.v2",
        "Vidore3PhysicsNemotron35Embed8BReranking.v2",
        "Vidore3TelecomNemotron35Embed8BReranking.v2",
    ],
    "relevant_docs_exceed_corpus": [
        "MSMARCO-FaHardNegatives",
        "MSMARCOHardNegatives",
        "NeuCLIR2022RetrievalHardNegatives",
        "NeuCLIR2023RetrievalHardNegatives",
    ],
    "small_image": [
        "FORBI2IRetrieval",  # min 1x1px query image present
        "GLDv2I2IRetrieval",  # min 7x7px document image present
        "Imagenet1k",  # min 8x10px image present
    ],
    "zero_relevant_docs": [
        "BrightRetrieval",
        "SciDocsDecontaminated",  # retain 71 source queries with only zero-score judgments to reproduce the published evaluation
        "NeuCLIR2023Retrieval",  # 4 queries (2 fas, 1 rus, 1 zho) only have score-0 judgments in the original qrels
        "TwitterHjerneRetrieval",
        "MomentSeekerT2VEventLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
        "MomentSeekerT2VGlobalLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
        "MomentSeekerT2VObjectLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
        "MomentSeekerTI2VEventLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
        "MomentSeekerTI2VGlobalLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
        "MomentSeekerTI2VObjectLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
        "MomentSeekerTV2VEventLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
        "MomentSeekerTV2VGlobalLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
        "MomentSeekerTV2VObjectLevelReranking",  # paper protocol: queries with no IoU>=0.3 10 s chunk are kept and score 0
    ],
    "impossible_unique_count": [
        # Genuine stats-generation inconsistency: unique_texts exceeds the
        # corpus/query count by a large, non-integer-multiple factor, not
        # explained by any known per-example packing -- num_documents/
        # num_queries themselves look undercounted relative to the actual
        # text rows scanned when the stats were computed.
        "BUCC",  # sentence2_statistics unique count is ~32x num_samples
        "MSMARCOv2",  # documents_text_statistics unique count is ~9x num_documents
    ],
}


def _task_known_issues() -> dict[str, set[str]]:
    task_known_issues: dict[str, set[str]] = {}
    for kind, names in KNOWN_ISSUES.items():
        for name in names:
            task_known_issues.setdefault(name, set()).add(kind)
    return task_known_issues


_DUPLICATE_RATIO_TOLERANCE = 0.01
# Large corpora routinely contain a small fraction of naturally-repeated
# short items (numbers, single words, boilerplate phrases, common audio
# clips reused across pairs, ...) without that being a quality problem, so
# an exact `unique_count == expected_count` requirement is too strict; the
# duplicate check only fires once the *share* of duplicates exceeds this.

# Values strictly greater than this many pixels (on both width and height)
# are required; e.g. 8 means an 8px-wide image is flagged as too small.
_MIN_IMAGE_DIMENSION = 8

_LENGTH_OUTLIER_RATIO = 50
_DURATION_OUTLIER_RATIO = 50
_DIMENSION_OUTLIER_RATIO = 20

# Outlier checks are reported as warnings, not failures
_WARNING_CHECK_KINDS = {
    "long_text",
    "long_audio",
    "long_video",
    "large_video_frame",
    # Diagnostic heuristics: a black/white image can be valid content, so these
    # flag samples for manual review rather than fail the task.
    "black_or_white_image",
    "black_or_white_gold_documents",
}

assert not (set(KNOWN_ISSUES) & _WARNING_CHECK_KINDS), (
    "A warning-kind check must not appear in KNOWN_ISSUES (it can never fail "
    "the test, so listing it would make the stale-entry check permanently fire)."
)

_AV_DURATION_RELATIVE_TOLERANCE = 0.05

_DUPLICATE_CHECK_EXEMPT_SUFFIXES = ("1_statistics", "2_statistics")
# Fields where `expected_count` (== num_samples) is *known* to be the wrong
# denominator by construction -- several summaries/labels are packed into
# each row, so `unique_texts` naturally exceeding num_samples several-fold
# isn't a stats bug, just a field this test has no accurate count for.
_DUPLICATE_CHECK_EXEMPT_FIELDS = {
    "candidates_labels_text_statistics",
    "human_summaries_statistics",
    "machine_summaries_statistics",
}


def _is_duplicate_check_exempt(field: str) -> bool:
    return (
        field.endswith(_DUPLICATE_CHECK_EXEMPT_SUFFIXES)
        or field in _DUPLICATE_CHECK_EXEMPT_FIELDS
    )


def _is_impossible_count_exempt(field: str) -> bool:
    return field in _DUPLICATE_CHECK_EXEMPT_FIELDS


def _expected_unique_count(
    field: str,
    num_samples: int | None,
    num_queries: int | None,
    num_documents: int | None,
) -> int | None:
    """The row count a field's `unique_*` should be compared against.

    For Retrieval, `num_samples` is `num_queries + num_documents` combined,
    not "one row per unique value" for either `documents_*` or `queries_*`
    fields individually -- those need their own, correct denominator.
    """
    if field.startswith("documents_"):
        return num_documents
    if field.startswith("queries_"):
        return num_queries
    return num_samples


def _is_duplicated(num_samples: int, unique_count: int) -> bool:
    """True once the duplicate share exceeds `_DUPLICATE_RATIO_TOLERANCE`."""
    return unique_count < num_samples * (1 - _DUPLICATE_RATIO_TOLERANCE)


def _is_outlier(average: float | None, value: float | None, ratio: float) -> bool:
    """True once `value` exceeds `average` by more than `ratio`x."""
    return (
        average is not None
        and value is not None
        and average > 0
        and value > average * ratio
    )


def _is_below_min(value: float | None, minimum: float) -> bool:
    return value is not None and not (value > minimum)


def _iter_stat_fields(split_stats: SplitDescriptiveStatistics) -> list[tuple[str, Any]]:
    """Top-level (field_name, value) pairs holding nested statistics dicts.

    Skips ``hf_subset_descriptive_stats``, which is handled separately by the
    caller since it holds per-language *splits*, not a statistics dict.
    """
    return [
        (key, value)
        for key, value in split_stats.items()
        if key != "hf_subset_descriptive_stats" and isinstance(value, dict)
    ]


def _text_field_quality(
    name: str, split: str, field: str, stats: TextStatistics
) -> tuple[int, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []
    min_text_length = stats["min_text_length"]
    if not (min_text_length > 3):
        errors.append(
            (
                f"short_text:{field}",
                f"{name} ({split}) contains documents which are extremely short in {field} ({min_text_length=}), this likely indicate poor quality samples.",
            )
        )

    max_text_length = stats["max_text_length"]
    average_text_length = stats["average_text_length"]
    if _is_outlier(average_text_length, max_text_length, _LENGTH_OUTLIER_RATIO):
        errors.append(
            (
                f"long_text:{field}",
                f"{name} ({split}) contains a document far longer than the rest of {field} ({max_text_length=}, {average_text_length=}), this can indicate a truncation/concatenation bug.",
            )
        )

    return stats["unique_texts"], errors


def _image_field_quality(
    name: str, split: str, field: str, stats: ImageStatistics
) -> tuple[int, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []

    black_or_white_images = stats.get("black_or_white_images")
    if black_or_white_images:
        errors.append(
            (
                f"black_or_white_image:{field}",
                f"{name} ({split}) contains pure black/white images in {field} ({black_or_white_images=}), worth checking whether they are placeholders.",
            )
        )

    min_image_width = stats["min_image_width"]
    min_image_height = stats["min_image_height"]
    if not (min_image_width > _MIN_IMAGE_DIMENSION) or not (
        min_image_height > _MIN_IMAGE_DIMENSION
    ):
        errors.append(
            (
                f"small_image:{field}",
                f"{name} ({split}) contains images which are extremely small in {field} ({min_image_width=}, {min_image_height=}), this likely indicate poor quality samples.",
            )
        )
    return stats["unique_images"], errors


def _audio_field_quality(
    name: str, split: str, field: str, stats: AudioStatistics
) -> tuple[int, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []

    min_duration_seconds = stats["min_duration_seconds"]
    if not (min_duration_seconds > 0):
        errors.append(
            (
                f"zero_length_audio:{field}",
                f"{name} ({split}) has zero-length audio clips in {field} ({min_duration_seconds=})",
            )
        )

    max_duration_seconds = stats["max_duration_seconds"]
    average_duration_seconds = stats["average_duration_seconds"]
    if _is_outlier(
        average_duration_seconds, max_duration_seconds, _DURATION_OUTLIER_RATIO
    ):
        errors.append(
            (
                f"long_audio:{field}",
                f"{name} ({split}) has an audio clip far longer than the rest of {field} ({max_duration_seconds=}, {average_duration_seconds=}), this can indicate a wrong clip boundary.",
            )
        )

    return stats["unique_audios"], errors


def _video_field_quality(
    name: str, split: str, field: str, stats: VideoStatistics
) -> tuple[int, list[tuple[str, str]]]:
    errors: list[tuple[str, str]] = []

    min_duration_seconds = stats.get("min_duration_seconds")
    if min_duration_seconds is not None and not (min_duration_seconds > 0):
        errors.append(
            (
                f"zero_length_video:{field}",
                f"{name} ({split}) has zero-length video clips in {field} ({min_duration_seconds=})",
            )
        )

    min_width = stats.get("min_width")
    min_height = stats.get("min_height")
    if _is_below_min(min_width, _MIN_IMAGE_DIMENSION) or _is_below_min(
        min_height, _MIN_IMAGE_DIMENSION
    ):
        errors.append(
            (
                f"small_video:{field}",
                f"{name} ({split}) contains video frames which are extremely small in {field} ({min_width=}, {min_height=}), this likely indicate poor quality samples.",
            )
        )

    max_duration_seconds = stats.get("max_duration_seconds")
    average_duration_seconds = stats.get("average_duration_seconds")
    if _is_outlier(
        average_duration_seconds, max_duration_seconds, _DURATION_OUTLIER_RATIO
    ):
        errors.append(
            (
                f"long_video:{field}",
                f"{name} ({split}) has a video clip far longer than the rest of {field} ({max_duration_seconds=}, {average_duration_seconds=}), this can indicate a wrong clip boundary.",
            )
        )

    max_width = stats.get("max_width")
    average_width = stats.get("average_width")
    max_height = stats.get("max_height")
    average_height = stats.get("average_height")
    if _is_outlier(average_width, max_width, _DIMENSION_OUTLIER_RATIO) or _is_outlier(
        average_height, max_height, _DIMENSION_OUTLIER_RATIO
    ):
        errors.append(
            (
                f"large_video_frame:{field}",
                f"{name} ({split}) has a video frame far larger than the rest of {field} ({max_width=}, {average_width=}, {max_height=}, {average_height=}), this can indicate a mis-decoded frame.",
            )
        )

    return stats["unique_videos"], errors


def _label_field_quality(
    name: str, split: str, field: str, stats: LabelStatistics
) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    unique_labels = stats["unique_labels"]
    if unique_labels < 2:
        errors.append(
            (
                f"too_few_labels:{field}",
                f"{name} ({split}) has fewer than 2 unique labels in {field} ({unique_labels=})",
            )
        )
    return errors


def _label_or_score_field_quality(
    name: str, split: str, field: str, stats: dict[str, Any]
) -> list[tuple[str, str]]:
    """Checks the remaining (non-media, non-duplicate-eligible) shapes."""
    if "unique_labels" in stats:
        return _label_field_quality(name, split, field, cast("LabelStatistics", stats))

    if "min_score" in stats and "max_score" in stats:
        score_stats = cast("ScoreStatistics", stats)
        if score_stats["min_score"] == score_stats["max_score"]:
            return [
                (
                    f"zero_label_variance:{field}",
                    f"{name} ({split}) has zero label variance in {field} (min_score == max_score == {score_stats['min_score']})",
                )
            ]

    elif "min_relevant_docs_per_query" in stats:
        relevant_docs_stats = cast("RelevantDocsStatistics", stats)
        if relevant_docs_stats["min_relevant_docs_per_query"] == 0:
            return [
                (
                    f"zero_relevant_docs:{field}",
                    f"{name} ({split}) has queries with zero relevant documents in {field}",
                )
            ]

    elif "min_top_ranked_per_query" in stats:
        top_ranked_stats = cast("TopRankedStatistics", stats)
        errors = []
        missing = top_ranked_stats.get("num_queries_without_candidates")
        if missing or top_ranked_stats["min_top_ranked_per_query"] == 0:
            message = (
                f"{name} ({split}) excludes {missing} judged queries from reranking because their candidate lists are missing or empty."
                if missing
                else f"{name} ({split}) has queries with zero top-ranked candidates in {field}"
            )
            errors.append((f"zero_top_ranked:{field}", message))
        if top_ranked_stats.get("min_relevant_docs_in_top_ranked_per_query") == 0:
            errors.append(
                (
                    f"zero_relevant_docs_in_top_ranked:{field}",
                    f"{name} ({split}) has queries with no positively judged documents in their top-ranked candidates.",
                )
            )
        missing_docs = top_ranked_stats.get("num_relevant_docs_not_in_top_ranked")
        if missing_docs:
            errors.append(
                (
                    f"missing_relevant_docs_in_top_ranked:{field}",
                    f"{name} ({split}) has {missing_docs} relevant query-document pairs missing from nonempty candidate lists.",
                )
            )
        return errors

    return []


def _field_quality(
    name: str,
    split: str,
    field: str,
    stats: dict[str, Any],
    expected_count: int | None,
    *,
    check_duplicates: bool = True,
) -> list[tuple[str, str]]:
    unique_count: int | None = None
    modality: str | None = None

    if "unique_texts" in stats:
        modality = "text"
        unique_count, errors = _text_field_quality(
            name, split, field, cast("TextStatistics", stats)
        )
    elif "unique_images" in stats:
        modality = "image"
        unique_count, errors = _image_field_quality(
            name, split, field, cast("ImageStatistics", stats)
        )
    elif "unique_audios" in stats:
        modality = "audio"
        unique_count, errors = _audio_field_quality(
            name, split, field, cast("AudioStatistics", stats)
        )
    elif "unique_videos" in stats:
        modality = "video"
        unique_count, errors = _video_field_quality(
            name, split, field, cast("VideoStatistics", stats)
        )
    else:
        errors = _label_or_score_field_quality(name, split, field, stats)

    if (
        check_duplicates
        and unique_count is not None
        and expected_count is not None
        and not _is_duplicate_check_exempt(field)
        and _is_duplicated(expected_count, unique_count)
    ):
        errors.append(
            (
                f"duplicate_{modality}:{field}",
                f"{name} ({split}) contains {modality} duplicates in {field} ({expected_count=}, unique_{modality}s={unique_count})",
            )
        )
    elif (
        unique_count is not None
        and expected_count is not None
        and not _is_impossible_count_exempt(field)
        and unique_count > expected_count
    ):
        errors.append(
            (
                f"impossible_unique_count:{field}",
                f"{name} ({split}) has more unique {modality}s in {field} than possible ({expected_count=}, unique_{modality}s={unique_count}) -- the stats are internally inconsistent.",
            )
        )

    return errors


def _relevant_docs_integrity_quality(
    name: str, split: str, split_stats: SplitDescriptiveStatistics
) -> list[tuple[str, str]]:
    """Qrels must only reference query and document IDs present in the split."""
    relevant_docs_stats = split_stats.get("relevant_docs_statistics")
    if not isinstance(relevant_docs_stats, dict):
        return []

    errors: list[tuple[str, str]] = []

    num_missing_query_ids = relevant_docs_stats.get("num_missing_query_ids")
    if num_missing_query_ids:
        errors.append(
            (
                "missing_qrel_query_ids",
                f"{name} ({split}) has qrels keyed on queries missing from the split ({num_missing_query_ids=}).",
            )
        )

    queries_with_all_gold_black_or_white = relevant_docs_stats.get(
        "queries_with_all_gold_black_or_white"
    )
    if queries_with_all_gold_black_or_white:
        errors.append(
            (
                "black_or_white_gold_documents",
                f"{name} ({split}) has queries whose every relevant document is a pure black/white image ({queries_with_all_gold_black_or_white=}), a stronger signal than stray blank images; review these queries first.",
            )
        )

    num_documents = split_stats.get("num_documents")
    unique_relevant_docs = relevant_docs_stats.get("unique_relevant_docs")
    num_missing_corpus_ids = relevant_docs_stats.get("num_missing_corpus_ids")
    if num_missing_corpus_ids is not None:
        if num_missing_corpus_ids:
            errors.append(
                (
                    "missing_qrel_corpus_ids",
                    f"{name} ({split}) has qrels referencing documents missing from the corpus ({num_missing_corpus_ids=}, {unique_relevant_docs=}).",
                )
            )
    elif (
        num_documents is not None
        and unique_relevant_docs is not None
        and unique_relevant_docs > num_documents
    ):
        errors.append(
            (
                "relevant_docs_exceed_corpus",
                f"{name} ({split}) has more unique relevant docs than documents in the corpus ({unique_relevant_docs=}, {num_documents=}), qrels likely reference IDs missing from the corpus.",
            )
        )
    return errors


def _audio_video_pair_quality(
    name: str, split: str, split_stats: SplitDescriptiveStatistics
) -> list[tuple[str, str]]:
    errors: list[tuple[str, str]] = []
    fields = dict(_iter_stat_fields(split_stats))
    for field, stats in fields.items():
        if "unique_audios" not in stats:
            continue
        video_field = field.replace("audio", "video")
        video_stats = fields.get(video_field)
        if not isinstance(video_stats, dict) or "unique_videos" not in video_stats:
            continue

        audio_value = stats.get("average_duration_seconds")
        video_value = video_stats.get("average_duration_seconds")
        if audio_value is None or video_value is None:
            continue
        if not math.isclose(
            audio_value, video_value, rel_tol=_AV_DURATION_RELATIVE_TOLERANCE
        ):
            errors.append(
                (
                    f"audio_video_length_mismatch:{field}",
                    f"{name} ({split}) has mismatched average_duration_seconds between {field} ({audio_value}) and {video_field} ({video_value})",
                )
            )

    return errors


def _split_quality(
    name: str,
    split: str,
    split_stats: SplitDescriptiveStatistics,
    *,
    candidate_columns: dict[str, int] | None = None,
) -> list[tuple[str, str]]:
    """Runs all checks against a single split's statistics"""
    errors: list[tuple[str, str]] = []

    num_samples = cast("int | None", split_stats.get("num_samples"))
    if num_samples is not None and num_samples == 0:
        errors.append(
            ("empty_split", f"{name} ({split}) has no samples ({num_samples=})")
        )

    unique_pairs = cast("int | None", split_stats.get("unique_pairs"))
    if unique_pairs is not None and num_samples is not None:
        if _is_duplicated(num_samples, unique_pairs):
            errors.append(
                (
                    "duplicate_pairs",
                    f"{name} ({split}) contains duplicate pairs ({num_samples=}, {unique_pairs=})",
                )
            )
        elif unique_pairs > num_samples:
            errors.append(
                (
                    "impossible_unique_count",
                    f"{name} ({split}) has more unique pairs than possible ({num_samples=}, {unique_pairs=}) -- the stats are internally inconsistent.",
                )
            )

    num_queries = cast("int | None", split_stats.get("num_queries"))
    num_documents = cast("int | None", split_stats.get("num_documents"))
    candidate_columns = candidate_columns or {}
    for field, stats in _iter_stat_fields(split_stats):
        expected_count = _expected_unique_count(
            field, num_samples, num_queries, num_documents
        )
        columns = candidate_columns.get(field)
        if columns is not None and expected_count is not None:
            expected_count *= columns
        # Image-text examples can share individual candidates across rows.
        errors += _field_quality(
            name, split, field, stats, expected_count, check_duplicates=columns is None
        )

    errors += _relevant_docs_integrity_quality(name, split, split_stats)
    errors += _audio_video_pair_quality(name, split, split_stats)

    # train-test leakage
    samples_in_train = split_stats.get("samples_in_train", None)
    if not (samples_in_train is None or samples_in_train == 0):
        errors.append(
            (
                "train_test_leakage",
                f"{name} ({split}) has an overlap between train and test ({samples_in_train=})",
            )
        )
    return errors


def _task_quality(task: AbsTask) -> list[tuple[str, str]]:
    """Returns ``(check_id, message)`` pairs; see `_split_quality`."""
    desc_stats = task.metadata.descriptive_stats
    name = task.metadata.name

    if desc_stats is None:
        return [("missing_stats", f"{name} has no descriptive statistics.")]

    candidate_columns = (
        Counter(
            f"{modality}_statistics"
            for modality in task._get_content_columns().values()
        )
        if isinstance(task, AbsTaskImageTextPairClassification)
        else {}
    )
    findings: list[tuple[str, str]] = []
    for split_name, split_stats in desc_stats.items():
        findings += _split_quality(
            name, split_name, split_stats, candidate_columns=candidate_columns
        )

        hf_subset_stats = split_stats.get("hf_subset_descriptive_stats")
        if not hf_subset_stats:
            continue

        subsets_by_check: dict[str, list[str]] = {}
        for hf_subset, subset_stats in hf_subset_stats.items():
            for check_id, _ in _split_quality(
                f"{name} [{hf_subset}]",
                split_name,
                subset_stats,
                candidate_columns=candidate_columns,
            ):
                subsets_by_check.setdefault(check_id, []).append(hf_subset)

        for check_id, subsets in subsets_by_check.items():
            shown = ", ".join(subsets[:5])
            more = f", +{len(subsets) - 5} more" if len(subsets) > 5 else ""
            findings.append(
                (
                    check_id,
                    f"{name} ({split_name}) fails '{check_id}' in {len(subsets)} hf_subset(s): {shown}{more}",
                )
            )

    return findings


def test_dataset_quality() -> None:
    tasks = get_tasks(
        exclude_superseded=False,
        exclude_aggregate=True,
        exclude_beta=False,
        exclude_private=False,
    )
    task_known_issues = _task_known_issues()

    errors: list[str] = []
    findings: list[str] = []
    stale_known_issues: list[str] = []
    for task in tasks:
        name = task.metadata.name
        exempt_check_ids = task_known_issues.get(name, set())
        seen_check_ids: set[str] = set()

        for check_id, message in _task_quality(task):
            kind = check_id.split(":", 1)[0]
            seen_check_ids.add(kind)
            if kind in _WARNING_CHECK_KINDS:
                findings.append(message)
                continue

            if kind not in exempt_check_ids:
                errors.append(message)

        for stale_check_id in exempt_check_ids - seen_check_ids:
            stale_known_issues.append(
                f"{name} is listed in KNOWN_ISSUES[{stale_check_id!r}] but no longer fails that check "
                "-- the dataset/stats were likely fixed; remove this entry from KNOWN_ISSUES."
            )

    for message in findings:
        warnings.warn(message, stacklevel=2)

    errors = stale_known_issues + errors

    if errors:
        raise AssertionError("\n".join([str(e) for e in errors]))


@pytest.mark.parametrize(
    ("unique_texts", "expected_check_ids"),
    [(3, []), (5, ["impossible_unique_count:text_statistics"])],
)
def test_image_text_candidate_counts(
    unique_texts: int, expected_check_ids: list[str]
) -> None:
    split_stats = cast(
        "SplitDescriptiveStatistics",
        {
            "num_samples": 2,
            "text_statistics": {
                "unique_texts": unique_texts,
                "min_text_length": 12,
                "max_text_length": 18,
                "average_text_length": 15,
            },
        },
    )
    findings = _split_quality(
        "task", "test", split_stats, candidate_columns={"text_statistics": 2}
    )
    assert [check_id for check_id, _ in findings] == expected_check_ids


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        (
            {"min_top_ranked_per_query": 0, "num_queries_without_candidates": 2},
            "2 judged queries",
        ),
        ({"min_top_ranked_per_query": 0}, "zero top-ranked candidates"),
        ({"min_top_ranked_per_query": 1, "num_queries_without_candidates": 0}, None),
    ],
)
def test_reranking_candidate_quality(
    stats: dict[str, int], expected: str | None
) -> None:
    split_stats = cast("SplitDescriptiveStatistics", {"top_ranked_statistics": stats})
    findings = _split_quality("task", "test", split_stats)
    if expected is None:
        assert findings == []
    else:
        [(check_id, message)] = findings
        assert check_id == "zero_top_ranked:top_ranked_statistics"
        assert expected in message


@pytest.mark.parametrize("minimum", [0, 1])
def test_relevant_candidates_per_query(minimum: int) -> None:
    split_stats = cast(
        "SplitDescriptiveStatistics",
        {
            "top_ranked_statistics": {
                "min_top_ranked_per_query": 2,
                "min_relevant_docs_in_top_ranked_per_query": minimum,
            }
        },
    )
    findings = _split_quality("task", "test", split_stats)
    expected = (
        ["zero_relevant_docs_in_top_ranked:top_ranked_statistics"]
        if minimum == 0
        else []
    )
    assert [check_id for check_id, _ in findings] == expected


def test_missing_relevant_docs_in_top_ranked() -> None:
    split_stats = cast(
        "SplitDescriptiveStatistics",
        {
            "top_ranked_statistics": {
                "min_top_ranked_per_query": 0,
                "num_queries_without_candidates": 1,
                "num_relevant_docs_not_in_top_ranked": 2,
            }
        },
    )
    findings = _split_quality("task", "test", split_stats)
    assert [check_id for check_id, _ in findings] == [
        "zero_top_ranked:top_ranked_statistics",
        "missing_relevant_docs_in_top_ranked:top_ranked_statistics",
    ]
    assert "2 relevant query-document pairs" in findings[1][1]


def test_black_or_white_checks_are_warnings() -> None:
    image_stats = cast(
        "ImageStatistics",
        {
            "min_image_width": 64,
            "min_image_height": 64,
            "unique_images": 1,
            "black_or_white_images": 1,
        },
    )
    _, image_checks = _image_field_quality(
        "task", "test", "documents_image_statistics", image_stats
    )
    split_stats = cast(
        "SplitDescriptiveStatistics",
        {
            "relevant_docs_statistics": {
                "num_missing_query_ids": 0,
                "num_missing_corpus_ids": 0,
                "queries_with_all_gold_black_or_white": 1,
            }
        },
    )
    qrel_checks = _relevant_docs_integrity_quality("task", "test", split_stats)

    kinds = {check_id.split(":", 1)[0] for check_id, _ in image_checks + qrel_checks}
    assert kinds == {"black_or_white_image", "black_or_white_gold_documents"}
    assert kinds <= _WARNING_CHECK_KINDS
