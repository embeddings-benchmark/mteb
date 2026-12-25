from .afri_xnli import AfriXNLI
from .indic_xnli_pair_classification import IndicXnliPairClassification
from .opusparcus_pc import OpusparcusPC
from .paws_x_pair_classification import PawsXPairClassification
from .pub_chem_wiki_pair_classification import PubChemWikiPairClassification
from .rte3 import RTE3
from .uae_place_names_pc import UAEPlaceNamesPC
from .x_stance import XStance
from .xnli import XNLI, XNLIV2

__all__ = [
    "RTE3",
    "XNLI",
    "XNLIV2",
    "AfriXNLI",
    "IndicXnliPairClassification",
    "OpusparcusPC",
    "PawsXPairClassification",
    "PubChemWikiPairClassification",
    "UAEPlaceNamesPC",
    "XStance",
]
