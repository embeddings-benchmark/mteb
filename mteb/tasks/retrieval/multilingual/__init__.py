from .abo_listing_it2it_retrieval import ABOListingIT2ITRetrieval
from .afri_mcqa_answer_retrieval import (
    AfriMCQAIA2TEngRetrieval,
    AfriMCQAIA2TRetrieval,
    AfriMCQAIT2TRetrieval,
)
from .afri_mcqa_retrieval import AfriMCQAA2IRetrieval, AfriMCQAI2ARetrieval
from .audio_caps import AudioCapsA2TRetrieval, AudioCapsT2ARetrieval
from .belebele_retrieval import BelebeleRetrieval
from .chinaopen_retrieval import ChinaOpenT2VRetrieval, ChinaOpenV2TRetrieval
from .common_voice import (
    CommonVoiceMicro21T2ARetrieval,
    CommonVoiceMini17A2TRetrieval,
    CommonVoiceMini17T2ARetrieval,
    CommonVoiceMini21A2TRetrieval,
    CommonVoiceMini21T2ARetrieval,
)
from .cross_lingual_semantic_discrimination_wmt19 import (
    CrossLingualSemanticDiscriminationWMT19,
)
from .cross_lingual_semantic_discrimination_wmt21 import (
    CrossLingualSemanticDiscriminationWMT21,
)
from .cur_ev1_retrieval import CUREv1Retrieval
from .euro_pirq_retrieval import EuroPIRQRetrieval
from .finnish_swedish_long_doc_retrieval import FinnishSwedishLongDocRetrieval
from .fleurs import (
    FleursA2TRetrieval,
    FleursA2TRetrievalV2,
    FleursT2ARetrieval,
    FleursT2ARetrievalV2,
)
from .glami_1m_retrieval import GLAMI1MI2TRetrieval, GLAMI1MT2IRetrieval
from .google_svq import (
    GoogleSVQA2TRetrieval,
    GoogleSVQA2TRetrievalV2,
    GoogleSVQT2ARetrieval,
    GoogleSVQT2ARetrievalV2,
)
from .image_name_it2a_retrieval import ImageNameIT2ARetrieval
from .indic_qa_retrieval import IndicQARetrieval
from .jam_alt import (
    JamAltArtistA2ARetrieval,
    JamAltArtistA2ARetrievalV2,
    JamAltLyricA2TRetrieval,
    JamAltLyricT2ARetrieval,
)
from .jina_vdr_bench_retrieval import (
    JinaVDRAirbnbSyntheticRetrieval,
    JinaVDRArabicChartQARetrieval,
    JinaVDRArabicInfographicsVQARetrieval,
    JinaVDRArxivQARetrieval,
    JinaVDRAutomobileCatelogRetrieval,
    JinaVDRBeveragesCatalogueRetrieval,
    JinaVDRChartQARetrieval,
    JinaVDRCharXivOCRRetrieval,
    JinaVDRDocQAAI,
    JinaVDRDocQAEnergyRetrieval,
    JinaVDRDocQAGovReportRetrieval,
    JinaVDRDocQAHealthcareIndustryRetrieval,
    JinaVDRDocVQARetrieval,
    JinaVDRDonutVQAISynHMPRetrieval,
    JinaVDREuropeanaDeNewsRetrieval,
    JinaVDREuropeanaEsNewsRetrieval,
    JinaVDREuropeanaFrNewsRetrieval,
    JinaVDREuropeanaItScansRetrieval,
    JinaVDREuropeanaNlLegalRetrieval,
    JinaVDRGitHubReadmeRetrieval,
    JinaVDRHindiGovVQARetrieval,
    JinaVDRHungarianDocQARetrieval,
    JinaVDRInfovqaRetrieval,
    JinaVDRJDocQARetrieval,
    JinaVDRJina2024YearlyBookRetrieval,
    JinaVDRMedicalPrescriptionsRetrieval,
    JinaVDRMMTabRetrieval,
    JinaVDRMPMQARetrieval,
    JinaVDROpenAINewsRetrieval,
    JinaVDROWIDChartsRetrieval,
    JinaVDRPlotQARetrieval,
    JinaVDRRamensBenchmarkRetrieval,
    JinaVDRShanghaiMasterPlanRetrieval,
    JinaVDRShiftProjectRetrieval,
    JinaVDRStanfordSlideRetrieval,
    JinaVDRStudentEnrollmentSyntheticRetrieval,
    JinaVDRTabFQuadRetrieval,
    JinaVDRTableVQARetrieval,
    JinaVDRTatQARetrieval,
    JinaVDRTQARetrieval,
    JinaVDRTweetStockSyntheticsRetrieval,
    JinaVDRWikimediaCommonsDocumentsRetrieval,
    JinaVDRWikimediaCommonsMapsRetrieval,
)
from .mintaka_retrieval import MintakaRetrieval
from .miracl_retrieval import (
    MIRACLRetrieval,
    MIRACLRetrievalHardNegatives,
    MIRACLRetrievalHardNegativesV2,
)
from .miracl_vision_retrieval import MIRACLVisionRetrieval
from .mkqa_retrieval import MKQARetrieval
from .mlqa_retrieval import MLQARetrieval
from .mmarco_retrieval import MMarcoRetrievalMultilingual
from .mr_tidy_retrieval import MrTidyRetrieval
from .multi30k_retrieval import Multi30kI2TRetrieval, Multi30kT2IRetrieval
from .multi_long_doc_retrieval import MultiLongDocRetrieval
from .multivent2_retrieval import (
    MultiVENT2MiniT2VARetrieval,
    MultiVENT2MiniT2VRetrieval,
)
from .mupler_retrieval import MuPLeRRetrieval
from .nanobeir_multilingual import (
    MultilingualNanoArguAnaRetrieval,
    MultilingualNanoClimateFeverRetrieval,
    MultilingualNanoDBPediaRetrieval,
    MultilingualNanoFEVERRetrieval,
    MultilingualNanoFiQA2018Retrieval,
    MultilingualNanoHotpotQARetrieval,
    MultilingualNanoMSMARCORetrieval,
    MultilingualNanoNFCorpusRetrieval,
    MultilingualNanoNQRetrieval,
    MultilingualNanoQuoraRetrieval,
    MultilingualNanoSCIDOCSRetrieval,
    MultilingualNanoSciFactRetrieval,
    MultilingualNanoTouche2020Retrieval,
)
from .nayanair_monobench_retrieval import (
    NayanaIRMonoBenchGujaratiRetrieval,
    NayanaIRMonoBenchKannadaRetrieval,
    NayanaIRMonoBenchMalayalamRetrieval,
    NayanaIRMonoBenchMarathiRetrieval,
    NayanaIRMonoBenchOdiaRetrieval,
    NayanaIRMonoBenchPunjabiRetrieval,
    NayanaIRMonoBenchSanskritRetrieval,
    NayanaIRMonoBenchTamilRetrieval,
)
from .neu_clir2022_retrieval import (
    NeuCLIR2022Retrieval,
    NeuCLIR2022RetrievalHardNegatives,
)
from .neu_clir2023_retrieval import (
    NeuCLIR2023Retrieval,
    NeuCLIR2023RetrievalHardNegatives,
)
from .news_retrieval import GlobalNewsRetrieval, PublicNewsRetrieval
from .omnilingual_asr_retrieval import (
    OmnilingualASRA2TRetrieval,
    OmnilingualASRT2ARetrieval,
)
from .public_health_qa_retrieval import PublicHealthQARetrieval
from .ru_sci_bench_retrieval import RuSciBenchCiteRetrieval, RuSciBenchCociteRetrieval
from .spoken_name_at2i_retrieval import SpokenNameAT2IRetrieval
from .spoken_translation_at2a_retrieval import SpokenTranslationAT2ARetrieval
from .spoken_wikipedia_retrieval import (
    SpokenWikipediaA2TRetrieval,
    SpokenWikipediaT2ARetrieval,
)
from .statcan_dialogue_dataset_retrieval import StatcanDialogueDatasetRetrieval
from .vaani_speech_text_retrieval import VaaniA2TRetrieval, VaaniT2ARetrieval
from .vdr_multilingual_retrieval import VDRMultilingualRetrieval
from .vidore2_bench_retrieval import (
    Vidore2BioMedicalLecturesRetrieval,
    Vidore2EconomicsReportsRetrieval,
    Vidore2ESGReportsHLRetrieval,
    Vidore2ESGReportsRetrieval,
)
from .vidore3_bench_retrieval import (
    Vidore3ComputerScienceRetrieval,
    Vidore3ComputerScienceRetrievalv2,
    Vidore3EnergyRetrieval,
    Vidore3EnergyRetrievalv2,
    Vidore3FinanceEnRetrieval,
    Vidore3FinanceEnRetrievalv2,
    Vidore3FinanceFrRetrieval,
    Vidore3FinanceFrRetrievalv2,
    Vidore3HrRetrieval,
    Vidore3HrRetrievalv2,
    Vidore3IndustrialRetrieval,
    Vidore3IndustrialRetrievalv2,
    Vidore3NuclearRetrieval,
    Vidore3NuclearRetrievalv2,
    Vidore3PharmaceuticalsRetrieval,
    Vidore3PharmaceuticalsRetrievalv2,
    Vidore3PhysicsRetrieval,
    Vidore3PhysicsRetrievalv2,
    Vidore3TelecomRetrieval,
    Vidore3TelecomRetrievalv2,
)
from .web_faq_retrieval import WebFAQRetrieval
from .wikimedia_landmark_vehicle_vt2i_retrieval import (
    WikimediaLandmarkVehicleVT2IRetrieval,
)
from .wikipedia_retrieval_multilingual import WikipediaRetrievalMultilingual
from .wit_t2i_retrieval import (
    WITI2TRetrieval,
    WITI2TRetrievalV2,
    WITT2IRetrieval,
    WITT2IRetrievalV2,
)
from .x_flickr30k_co_t2i_retrieval import (
    XFlickr30kCoI2TRetrieval,
    XFlickr30kCoT2IRetrieval,
)
from .x_market_retrieval import XMarket
from .x_qu_ad_retrieval import XQuADRetrieval
from .xm3600_t2i_retrieval import XM3600I2TRetrieval, XM3600T2IRetrieval
from .xpqa_retrieval import XPQARetrieval

__all__ = [
    "ABOListingIT2ITRetrieval",
    "AfriMCQAA2IRetrieval",
    "AfriMCQAI2ARetrieval",
    "AfriMCQAIA2TEngRetrieval",
    "AfriMCQAIA2TRetrieval",
    "AfriMCQAIT2TRetrieval",
    "AudioCapsA2TRetrieval",
    "AudioCapsT2ARetrieval",
    "BelebeleRetrieval",
    "CUREv1Retrieval",
    "ChinaOpenT2VRetrieval",
    "ChinaOpenV2TRetrieval",
    "CommonVoiceMicro21T2ARetrieval",
    "CommonVoiceMini17A2TRetrieval",
    "CommonVoiceMini17T2ARetrieval",
    "CommonVoiceMini21A2TRetrieval",
    "CommonVoiceMini21T2ARetrieval",
    "CrossLingualSemanticDiscriminationWMT19",
    "CrossLingualSemanticDiscriminationWMT21",
    "EuroPIRQRetrieval",
    "FinnishSwedishLongDocRetrieval",
    "FleursA2TRetrieval",
    "FleursA2TRetrievalV2",
    "FleursT2ARetrieval",
    "FleursT2ARetrievalV2",
    "GLAMI1MI2TRetrieval",
    "GLAMI1MT2IRetrieval",
    "GlobalNewsRetrieval",
    "GoogleSVQA2TRetrieval",
    "GoogleSVQA2TRetrievalV2",
    "GoogleSVQT2ARetrieval",
    "GoogleSVQT2ARetrievalV2",
    "ImageNameIT2ARetrieval",
    "IndicQARetrieval",
    "JamAltArtistA2ARetrieval",
    "JamAltArtistA2ARetrievalV2",
    "JamAltLyricA2TRetrieval",
    "JamAltLyricT2ARetrieval",
    "JinaVDRAirbnbSyntheticRetrieval",
    "JinaVDRArabicChartQARetrieval",
    "JinaVDRArabicInfographicsVQARetrieval",
    "JinaVDRArxivQARetrieval",
    "JinaVDRAutomobileCatelogRetrieval",
    "JinaVDRBeveragesCatalogueRetrieval",
    "JinaVDRCharXivOCRRetrieval",
    "JinaVDRChartQARetrieval",
    "JinaVDRDocQAAI",
    "JinaVDRDocQAEnergyRetrieval",
    "JinaVDRDocQAGovReportRetrieval",
    "JinaVDRDocQAHealthcareIndustryRetrieval",
    "JinaVDRDocVQARetrieval",
    "JinaVDRDonutVQAISynHMPRetrieval",
    "JinaVDREuropeanaDeNewsRetrieval",
    "JinaVDREuropeanaEsNewsRetrieval",
    "JinaVDREuropeanaFrNewsRetrieval",
    "JinaVDREuropeanaItScansRetrieval",
    "JinaVDREuropeanaNlLegalRetrieval",
    "JinaVDRGitHubReadmeRetrieval",
    "JinaVDRHindiGovVQARetrieval",
    "JinaVDRHungarianDocQARetrieval",
    "JinaVDRInfovqaRetrieval",
    "JinaVDRJDocQARetrieval",
    "JinaVDRJina2024YearlyBookRetrieval",
    "JinaVDRMMTabRetrieval",
    "JinaVDRMPMQARetrieval",
    "JinaVDRMedicalPrescriptionsRetrieval",
    "JinaVDROWIDChartsRetrieval",
    "JinaVDROpenAINewsRetrieval",
    "JinaVDRPlotQARetrieval",
    "JinaVDRRamensBenchmarkRetrieval",
    "JinaVDRShanghaiMasterPlanRetrieval",
    "JinaVDRShiftProjectRetrieval",
    "JinaVDRStanfordSlideRetrieval",
    "JinaVDRStudentEnrollmentSyntheticRetrieval",
    "JinaVDRTQARetrieval",
    "JinaVDRTabFQuadRetrieval",
    "JinaVDRTableVQARetrieval",
    "JinaVDRTatQARetrieval",
    "JinaVDRTweetStockSyntheticsRetrieval",
    "JinaVDRWikimediaCommonsDocumentsRetrieval",
    "JinaVDRWikimediaCommonsMapsRetrieval",
    "MIRACLRetrieval",
    "MIRACLRetrievalHardNegatives",
    "MIRACLRetrievalHardNegativesV2",
    "MIRACLVisionRetrieval",
    "MKQARetrieval",
    "MLQARetrieval",
    "MMarcoRetrievalMultilingual",
    "MintakaRetrieval",
    "MrTidyRetrieval",
    "MuPLeRRetrieval",
    "Multi30kI2TRetrieval",
    "Multi30kT2IRetrieval",
    "MultiLongDocRetrieval",
    "MultiVENT2MiniT2VARetrieval",
    "MultiVENT2MiniT2VRetrieval",
    "MultilingualNanoArguAnaRetrieval",
    "MultilingualNanoClimateFeverRetrieval",
    "MultilingualNanoDBPediaRetrieval",
    "MultilingualNanoFEVERRetrieval",
    "MultilingualNanoFiQA2018Retrieval",
    "MultilingualNanoHotpotQARetrieval",
    "MultilingualNanoMSMARCORetrieval",
    "MultilingualNanoNFCorpusRetrieval",
    "MultilingualNanoNQRetrieval",
    "MultilingualNanoQuoraRetrieval",
    "MultilingualNanoSCIDOCSRetrieval",
    "MultilingualNanoSciFactRetrieval",
    "MultilingualNanoTouche2020Retrieval",
    "NayanaIRMonoBenchGujaratiRetrieval",
    "NayanaIRMonoBenchKannadaRetrieval",
    "NayanaIRMonoBenchMalayalamRetrieval",
    "NayanaIRMonoBenchMarathiRetrieval",
    "NayanaIRMonoBenchOdiaRetrieval",
    "NayanaIRMonoBenchPunjabiRetrieval",
    "NayanaIRMonoBenchSanskritRetrieval",
    "NayanaIRMonoBenchTamilRetrieval",
    "NeuCLIR2022Retrieval",
    "NeuCLIR2022RetrievalHardNegatives",
    "NeuCLIR2023Retrieval",
    "NeuCLIR2023RetrievalHardNegatives",
    "OmnilingualASRA2TRetrieval",
    "OmnilingualASRT2ARetrieval",
    "PublicHealthQARetrieval",
    "PublicNewsRetrieval",
    "RuSciBenchCiteRetrieval",
    "RuSciBenchCociteRetrieval",
    "SpokenNameAT2IRetrieval",
    "SpokenTranslationAT2ARetrieval",
    "SpokenWikipediaA2TRetrieval",
    "SpokenWikipediaT2ARetrieval",
    "StatcanDialogueDatasetRetrieval",
    "VDRMultilingualRetrieval",
    "VaaniA2TRetrieval",
    "VaaniT2ARetrieval",
    "Vidore2BioMedicalLecturesRetrieval",
    "Vidore2ESGReportsHLRetrieval",
    "Vidore2ESGReportsRetrieval",
    "Vidore2EconomicsReportsRetrieval",
    "Vidore3ComputerScienceRetrieval",
    "Vidore3ComputerScienceRetrievalv2",
    "Vidore3EnergyRetrieval",
    "Vidore3EnergyRetrievalv2",
    "Vidore3FinanceEnRetrieval",
    "Vidore3FinanceEnRetrievalv2",
    "Vidore3FinanceFrRetrieval",
    "Vidore3FinanceFrRetrievalv2",
    "Vidore3HrRetrieval",
    "Vidore3HrRetrievalv2",
    "Vidore3IndustrialRetrieval",
    "Vidore3IndustrialRetrievalv2",
    "Vidore3NuclearRetrieval",
    "Vidore3NuclearRetrievalv2",
    "Vidore3PharmaceuticalsRetrieval",
    "Vidore3PharmaceuticalsRetrievalv2",
    "Vidore3PhysicsRetrieval",
    "Vidore3PhysicsRetrievalv2",
    "Vidore3TelecomRetrieval",
    "Vidore3TelecomRetrievalv2",
    "WITI2TRetrieval",
    "WITI2TRetrievalV2",
    "WITT2IRetrieval",
    "WITT2IRetrievalV2",
    "WebFAQRetrieval",
    "WikimediaLandmarkVehicleVT2IRetrieval",
    "WikipediaRetrievalMultilingual",
    "XFlickr30kCoI2TRetrieval",
    "XFlickr30kCoT2IRetrieval",
    "XM3600I2TRetrieval",
    "XM3600T2IRetrieval",
    "XMarket",
    "XPQARetrieval",
    "XQuADRetrieval",
]
