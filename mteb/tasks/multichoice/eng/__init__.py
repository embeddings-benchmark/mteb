from .av_speaker_bench import (
    AVSpeakerBenchVideoAudioCentricQA,
    AVSpeakerBenchVideoCentricQA,
)
from .avmeme_exam import AVMemeExamVideoAudioCentricQA, AVMemeExamVideoCentricQA
from .avqa import AVQAVideoAudioCentricQA, AVQAVideoCentricQA
from .blink_it2i_multi_choice import BLINKIT2IMultiChoice
from .blink_it2t_multi_choice import BLINKIT2TMultiChoice
from .camerabench_caption_swap import CameraBenchCaptionSwapVideoCentricQA
from .chai_caption_swap import CHAICaptionSwapVideoCentricQA
from .cv_bench import CVBenchCount, CVBenchDepth, CVBenchDistance, CVBenchRelation
from .daily_omni import DailyOmniVideoAudioCentricQA, DailyOmniVideoCentricQA
from .egoschema import EgoSchemaVideoCentricQA
from .mmvu import MMVUVideoCentricQA
from .nextqa import NExTQAVideoCentricQA
from .omni_video_bench import (
    OmniVideoBenchVideoAudioCentricQA,
    OmniVideoBenchVideoCentricQA,
)
from .perception_test import (
    PerceptionTestVideoAudioCentricQA,
    PerceptionTestVideoCentricQA,
)
from .star_bench import (
    STARBenchFeasibilityVideoAudioCentricQA,
    STARBenchFeasibilityVideoCentricQA,
    STARBenchInteractionVideoAudioCentricQA,
    STARBenchInteractionVideoCentricQA,
    STARBenchPredictionVideoAudioCentricQA,
    STARBenchPredictionVideoCentricQA,
    STARBenchSequenceVideoAudioCentricQA,
    STARBenchSequenceVideoCentricQA,
)
from .video_mme import VideoMMEShortVideoAudioCentricQA, VideoMMEShortVideoCentricQA
from .worldqa import WorldQAVideoAudioCentricQA, WorldQAVideoCentricQA
from .worldsense import WorldSense1MinVideoAudioCentricQA, WorldSense1MinVideoCentricQA

__all__ = [
    "AVMemeExamVideoAudioCentricQA",
    "AVMemeExamVideoCentricQA",
    "AVQAVideoAudioCentricQA",
    "AVQAVideoCentricQA",
    "AVSpeakerBenchVideoAudioCentricQA",
    "AVSpeakerBenchVideoCentricQA",
    "BLINKIT2IMultiChoice",
    "BLINKIT2TMultiChoice",
    "CHAICaptionSwapVideoCentricQA",
    "CVBenchCount",
    "CVBenchDepth",
    "CVBenchDistance",
    "CVBenchRelation",
    "CameraBenchCaptionSwapVideoCentricQA",
    "DailyOmniVideoAudioCentricQA",
    "DailyOmniVideoCentricQA",
    "EgoSchemaVideoCentricQA",
    "MMVUVideoCentricQA",
    "NExTQAVideoCentricQA",
    "OmniVideoBenchVideoAudioCentricQA",
    "OmniVideoBenchVideoCentricQA",
    "PerceptionTestVideoAudioCentricQA",
    "PerceptionTestVideoCentricQA",
    "STARBenchFeasibilityVideoAudioCentricQA",
    "STARBenchFeasibilityVideoCentricQA",
    "STARBenchInteractionVideoAudioCentricQA",
    "STARBenchInteractionVideoCentricQA",
    "STARBenchPredictionVideoAudioCentricQA",
    "STARBenchPredictionVideoCentricQA",
    "STARBenchSequenceVideoAudioCentricQA",
    "STARBenchSequenceVideoCentricQA",
    "VideoMMEShortVideoAudioCentricQA",
    "VideoMMEShortVideoCentricQA",
    "WorldQAVideoAudioCentricQA",
    "WorldQAVideoCentricQA",
    "WorldSense1MinVideoAudioCentricQA",
    "WorldSense1MinVideoCentricQA",
]
