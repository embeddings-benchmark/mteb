from .advance import ADVANCEImageAudioClassification
from .ambient_acoustic_context import AmbientAcousticContextClassification
from .beehive import BeehiveStatesClassification
from .beijing_opera import BeijingOpera
from .bird_clef import BirdCLEFClassification
from .diving48_classification import Diving48ClassificationV1, Diving48ClassificationV2
from .esc50 import ESC50Classification
from .fsdkaggle2018 import FSDKaggle2018Classification
from .gtzan_genre import GTZANGenre
from .gunshot_triangulation import GunshotTriangulation
from .inat_calling_species import INatCallingSpeciesImageAudioClassification
from .inat_sounds import INatSoundsClassification
from .ipn_hand_classification import IPNHandVideoClassification
from .mridingham_stroke import MridinghamStroke
from .mridingham_tonic import MridinghamTonic
from .n_synth import NSynth
from .tau_acoustic_scenes_2022_mobile import TAUAcousticScenes2022Mobile
from .tut_acoustic_scenes import (
    TUTAcousticScenesClassification,
    TUTAcousticScenesClassificationV2,
)
from .urban_sound8k import UrbanSound8kClassification

__all__ = [
    "ADVANCEImageAudioClassification",
    "AmbientAcousticContextClassification",
    "BeehiveStatesClassification",
    "BeijingOpera",
    "BirdCLEFClassification",
    "Diving48ClassificationV1",
    "Diving48ClassificationV2",
    "ESC50Classification",
    "FSDKaggle2018Classification",
    "GTZANGenre",
    "GunshotTriangulation",
    "INatCallingSpeciesImageAudioClassification",
    "INatSoundsClassification",
    "IPNHandVideoClassification",
    "MridinghamStroke",
    "MridinghamTonic",
    "NSynth",
    "TAUAcousticScenes2022Mobile",
    "TUTAcousticScenesClassification",
    "TUTAcousticScenesClassificationV2",
    "UrbanSound8kClassification",
]
