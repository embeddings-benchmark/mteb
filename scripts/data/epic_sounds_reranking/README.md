# EPIC-SOUNDS audio-video reranking

`create_data.py` builds `mteb/EPICSoundsA2VReranking` and `mteb/EPICSoundsV2AReranking` (the same 366 clips, with the
roles of audio and video swapped) from the EPIC-SOUNDS and EPIC-KITCHENS-100 annotations and the original
EPIC-KITCHENS videos. The final dataset has six classes, 61 clips each: `water`, `cut / chop`, `rustle`, `scrub /
scrape / scour / wipe`, `open / close` and `stir / mix / whisk`. A seventh candidate class, `pour`, is dropped
because only 15 of its clips pass the rules and caps.

Of the 68,090 annotated events of the training and validation splits, an event is used if its class is one of seven
hand-action classes, the annotator's first description agrees with the class, and it has a 1 s stretch with no other
annotated sound that lies inside a matching EPIC-KITCHENS-100 action. The cut clip must be audible above its
surroundings, free of speech and music, and not dark or frozen. That leaves 2,047 clips.

These were checked in sampling order by a vision-language model (Claude Fable 5.2) from 4 frames per clip, without
the label: a clip was kept if the model named the labelled action, saw it clearly, and saw no second sounding action
(`frame_check_verdicts.csv`, 611 of 910 kept). The model was shown sheets of 7 clips, one row of frames 1, 10, 19 and
28 per clip, with no label or id, and recorded for each clip which of the seven classes it saw (or none), whether the
action was clearly in view, and any second sounding action; a script then compared this with the label. The other
1,137 rule-passing clips were never looked at and are not used; clips were checked in batches while the downloads
ran, so 568 of them stand before the last selected clip of their class in the final order. The same model looked at
the kept clips again as spectrograms, with the label, and removed 16 plainly unusable ones
(`spectrogram_check_verdicts.csv`: no visible event, masked by a steady noise, or tonal). The two CSVs cover only the
910 and 611 clips looked at. The same model, shown 4 other frames of
72 final clips (12 per class) without the label, named the labelled class for 71. Claude Opus 5.6 then checked
all 366 final clips with the fixed prompt in `check_prompt.md`, also without the label, and named the labelled class
for 364. No person looked at or listened to the clips.

Each class is capped at 2 clips per video and 8 per participant, so that no single video or kitchen dominates a class
(at most 15% of any query's relevant clips come from one participant). 2/8 is the stricter of the two cap settings
tried (2/8 and 3/10) under which six classes still have at least 60 clips. `pour` keeps only 15 clips and is dropped.
The six remaining classes are cut to 61 clips each, the size of the smallest one (`stir_mix_whisk`), so every class
has the same number of relevant documents. Per (video, class), at most 6 events are cut from the source video: more
than can be kept, so the checks still leave enough.
