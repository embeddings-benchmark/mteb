# Sudan-MM image + spoken caption classification

A classification view of [Sudan-MM](https://huggingface.co/datasets/{source_repo}) for use with [MTEB](https://github.com/embeddings-benchmark/mteb). Each item is a photo of everyday life in Sudan together with a spoken Sudanese Arabic caption of that photo, recorded by a human speaker. The label is one of 9 thematic categories. Chance accuracy is 11.1% and always predicting the largest test class gives {majority}%.

## Source

* Dataset: [{source_repo}](https://huggingface.co/datasets/{source_repo}/tree/{source_revision}), revision `{source_revision}`.
* Licence: Apache 2.0, as declared by the source dataset card (`license: apache-2.0`, "This dataset is released under the Apache 2.0 License"). This derived dataset keeps the same licence.
* The source card describes the data as the outcome of a shared task held in 2025 in which five teams "collected and annotated media depicting everyday Sudanese life". Each team had to submit, per item, "an original image", a Modern Standard Arabic caption, a Sudanese Arabic caption, "a spoken MP3 audio recording of the Sudanese caption (5 to 15 s)" and a category label from a predefined list.

## Construction

1. Read `images.csv` (2,742 photos). Videos are not used.
2. Keep the photos that have a category label and a spoken caption. All 1,000 photos of one team have no category label (`Uncategorized`) and are dropped, because the task needs a label.
3. Validate every photo and recording. The photo must decode. The recording must decode completely, last between 1 and 30 seconds and must not be silent. Exact duplicate photos are kept once.
4. Re-encode the media. Photos are rotated according to their EXIF orientation, converted to RGB, downscaled so that the longer side is at most 1024 pixels and stored as JPEG (quality 90) without metadata. Recordings (MP3 and M4A in the source) are decoded, mixed to mono, resampled to 16 kHz and stored as FLAC.
5. Group photos that are near-identical (64 bit difference hash within 4 bits) or that share a recording or a written caption. {n_grouped} items fall into {n_groups} such groups. A group is never divided between train and test.
6. Split per category. The test split takes at most 150 items of a category and always leaves at least 24 for training. The test quota of a category is spread over the teams in proportion to their share of that category. All remaining items form the train split. The order is fixed by a hash of the item id and a seed (42).

Rows excluded and why:

| Reason | Rows |
| --- | --- |
{drop_table}

## Splits

| Category | Train | Test |
| --- | --- | --- |
{category_table}

Total: {n_train} train, {n_test} test.

## Columns

| Column | Content |
| --- | --- |
| `id` | Source item id, for example `Image_0001` |
| `image` | The photo |
| `audio` | The spoken Sudanese Arabic caption, 16 kHz mono FLAC, {audio_min} to {audio_max} seconds (median {audio_median}) |
| `label` | Category as a class label |
| `category` | Category name |
| `team` | Contributing team |
| `caption_sudanese` | Written Sudanese Arabic caption that the speaker read |
| `caption_msa` | Written Modern Standard Arabic caption |

The MTEB task uses only `image`, `audio` and `label`. The written captions are kept for analysis, for example for a text only control.

## Caveats

* **Provenance of the photos is not documented.** The source card asks for "an original image" but does not say whether every team took its photos itself. The technical requirements document and the `LICENSE` file that the card links to are not in the source repository. Only {n_exif} of the {n_kept} photos used here carry camera EXIF data. Part of the photos are plainly phone pictures taken by the contributors. Others (aerial views, a few pictures with EXIF data of cameras from the 2000s, some pictures with the watermark of a photographer) may have been collected from elsewhere. Treat the Apache 2.0 licence as the statement of the source organisers.
* **The labels are noisy and the classes overlap.** Each team labelled its own items with its own terms and the organisers normalised them to 9 classes. A street with shops can be `Marketplaces`, `Urban & City Life` or `Public Spaces & Infrastructure`.
* **Team, speaker and category are correlated.** Each team recorded its own captions and the teams favoured different categories, so the voice alone may carry some information about the label. The team alone predicts the test label with 16.4% accuracy.
* **The caption describes the photo.** The spoken caption often names what is shown, so the audio is not independent evidence. Models that understand Sudanese Arabic speech can use it. Models that do not can still classify from the photo.
* **The photo alone is enough.** In the baselines below, a model that sees only the photo scores within about one point of a model that also hears the caption. The task does not measure audio-visual fusion.
* The recordings were not checked by listening. The source describes them as spoken recordings made by the contributors.
* The classes are imbalanced. The test split caps the large classes at 150 items, the smallest classes have about 60.
* People are visible in some photos and the recordings are voices of the contributors.

## Baselines

Few-shot linear probe of MTEB (8 training items per class, 10 draws), accuracy on the test split. Differences below about 2 points are noise.

| Input | jina-embeddings-v5-omni-nano | LCO-Embedding-Omni-3B |
| --- | --- | --- |
| photo + spoken caption (the task) | 55.1 | 56.6 |
| photo only | 55.8 | 55.3 |
| spoken caption only | 28.3 | 34.0 |
| written Sudanese caption only | 49.1 | 50.4 |
| photo + recording of another item | 49.0 | 52.3 |
| recording + photo of another item | 20.7 | 13.6 |

A random encoder scores 10.9.

## Citation

```bibtex
@dataset{{sudanmm2025,
  title     = {{Sudan-MM: A Multimodal Dataset of Sudanese Arabic}},
  author    = {{Sudan-MM Organizers}},
  year      = {{2025}},
  license   = {{Apache-2.0}},
  url       = {{https://huggingface.co/datasets/IndabaXSudan/Sudan-MM}},
}}
```
