# FlickrSoundSourceI2VARetrieval / FlickrSoundSourceVA2IRetrieval

`create_data.py` builds both datasets from YFCC100M videos and Open Images photos. The steps are listed at its top.
`checks.py` has the model checks with their prompts, and `sources.py` the 44 sound sources that were searched; 23 are left.

Claude Opus 5.6 checked frames of the selected videos and the photos with the prompt in `review_prompt.md`. Its answers
are in [review.csv](https://huggingface.co/datasets/mteb/FlickrSoundSourceI2VARetrieval/blob/main/review.csv) on the Hub.
No person checked the files.
