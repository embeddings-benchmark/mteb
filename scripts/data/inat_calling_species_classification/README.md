# INatCallingSpeciesImageAudioClassification

`create_data.py` builds [`mteb/INatCallingSpeciesImageAudioClassification`](https://huggingface.co/datasets/mteb/INatCallingSpeciesImageAudioClassification)
from iNaturalist. Why the limits in the script are set as they are:

- 40 species per taxon: the most-observed species, so each one has enough open-licence observations.
- Newest 150 observations per species: caps the common species and keeps the download small.
- At most 3 observations per observer and species: one prolific observer cannot fill a species.
- At most 29 API pages (5,800 observations) scanned per species: bounds the number of API calls (one per second).
- At least 20 observations per species, 8 in train and 5 in test: every species has few-shot training data and a test set.
- First 30 s of each sound: calls repeat, so 30 s is enough, and it keeps the files small (most sounds are shorter; 477 were cut).

Of the 5,534 collected observations, these were dropped:

| Reason | Rows |
|---|---|
| SigLIP2 zero-shot photo filter: no photo shows the animal (habitat shots, spectrogram screenshots, ...) | 1,940 |
| Photo or sound identical to an earlier observation | 43 |
| Sound could not be downloaded or converted | 1 |
| Species with fewer than 20 observations, or fewer than 8 train / 5 test | 586 |
| Test observation with a same-species train observation on the same day within 2 km | 5 |

This leaves 2,959 observations of 75 species (train 1,976 / test 983).
