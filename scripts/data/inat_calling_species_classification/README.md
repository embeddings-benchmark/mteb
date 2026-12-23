# INatCallingSpeciesImageAudioClassification

`create_data.py` builds [`mteb/INatCallingSpeciesImageAudioClassification`](https://huggingface.co/datasets/mteb/INatCallingSpeciesImageAudioClassification)
from iNaturalist.

## Limits and what they remove

The counts below come from a second pass over the iNaturalist API with the same filters. That pass was limited to
observation ids up to the newest one in the build, and it gives the same observations for 119 of the 120 species.

| Step | Why | Effect |
|---|---|---|
| Research grade, not captive, photo and sound under CC0, CC BY or CC BY-NC | every item needs an open licence | 8,851 observations of the 120 species below |
| 40 species per taxon, most observations first | the 41st species has only 29 (frogs), 27 (orthopterans) and 23 (cicadas) observations. Of the 15 species in the top 40 with 29 or fewer, only 4 reached 20 items | 120 species |
| At most 3 observations per observer and species | one observer cannot fill a species, and the observer-disjoint split needs several observers per species | removes 2,205 observations (1,350 from the 75 kept species, 855 from the 45 dropped ones) |
| Newest 150 per species | caps the most common species | removes 149 observations from 8 species |
| At most 29 API pages per species | bounds the number of API calls | never reached (no species needed more than 2 pages) |
| Photo filter (below) | removes observations with no photo of the animal | removes 1,940 of 5,534 observations |
| Identical photo or sound, or sound not downloadable | | removes 44 observations |
| At least 20 items per species | with a 1/3 test split this gives at least 13 train items for the 16-shot classifier | removes 45 species (586 rows): 15 had fewer than 20 observations before the photo filter, 30 fell below 20 after it |
| At least 8 train and 5 test items per species | | removes no species |
| Test item with a same-species train item from the same day within 2 km | probably the same calling animal | removes 5 test rows |
| First 30 s of each sound | calls repeat, and short files stay small | 477 sounds are cut |

This leaves 2,959 observations of 75 species (train 1,976, test 983, 6 to 39 test items per species).
Without the per-observer limit, about 23 of the 45 dropped species would have reached 20 items (estimate from their
photo-filter pass rate).

## Photo filter check

SigLIP2 (`google/siglip2-so400m-patch14-384`) labels each of the first 6 photos of an observation against 11
prompts. A photo can be used when its top prompt is the animal group. An observation is dropped when none of its
photos can be used.

To check the filter, Qwen3.5-27B was shown each photo of a random sample (seed 0): 300 published items and 300 of the
1,940 dropped observations (358 photos). It answered with one of seven letters: live animal clearly visible; live
animal small or hidden; shed skin or dead animal; spectrogram or recording app; other screenshot; habitat, sky or a
dark photo; another animal.

| | Count |
|---|---|
| Published photo shows a live animal clearly | 230 / 300 |
| Published photo shows a live animal, small or hidden | 34 / 300 |
| Published photo shows a shed skin or dead animal | 23 / 300 |
| Published photo shows no animal (mostly frog eggs or murky water) | 13 / 300 |
| Dropped observation has a photo with a live animal, small or hidden | 16 / 300 |
| Dropped observation has a photo with a live animal, clearly visible | 1 / 300 |

The filter and the VLM agree on 547 of 600 observations (91%). Kept with no live animal visible: 36 of 300 (12%).
Dropped with a visible animal: 17 of 300 (6%). Most dropped photos are habitat shots (199) or spectrograms (133).
"Shed skin or dead" also catches some live cicadas, so 12% is an upper bound. A second model (Qwen3-VL-30B-A3B)
agrees with Qwen3.5-27B on 89% of the observations.
