# EPIC-SOUNDS audio-video reranking

`create_data.py` builds `mteb/EPICSoundsA2VReranking` and `mteb/EPICSoundsV2AReranking` from the EPIC-SOUNDS and
EPIC-KITCHENS-100 annotations and the EPIC-KITCHENS videos. Both use the same 366 one-second clips: 61 for each of
`water`, `cut / chop`, `rustle`, `scrub / scrape / scour / wipe`, `open / close` and `stir / mix / whisk`.

1. Rules: the sound annotation agrees with an EPIC-KITCHENS-100 action, no other annotated sound overlaps, and the clip
   is audible, free of speech and music, and not dark or frozen. This leaves 2,047 clips.
2. Frame check: Claude Fable 5.2 looked at 4 frames of 910 clips, without the label. 611 were kept, where it named the
   labelled action, saw it clearly and saw no second action ([verdicts](https://huggingface.co/datasets/mteb/EPICSoundsA2VReranking/blob/main/frame_check_verdicts.csv)).
   The other 1,137 clips were not looked at and are not used.
3. Spectrogram check: the same model removed 16 of the 611 with no usable sound
   ([verdicts](https://huggingface.co/datasets/mteb/EPICSoundsA2VReranking/blob/main/spectrogram_check_verdicts.csv)).
   No fixed prompt was kept for these two checks.
4. Caps: 2 clips per video and 8 per participant in each class, so that no single kitchen dominates. `pour` is dropped
   because only 15 clips are left, and the other classes are cut to 61, the size of the smallest one.

The frame check makes the task easier: `facebook/pe-av-large-16-frame` has an A2V MAP of 0.68 on 32 kept clips per class
and 0.47 on 32 clips per class that the check rejected. It is needed because the video is silent, so a clip in which the
action cannot be seen cannot be matched.

Claude Opus 5.6 checked the final clips with the prompt in `check_prompt.md`, without the label, and named the right
class for 364 of 366. No person checked the clips.
