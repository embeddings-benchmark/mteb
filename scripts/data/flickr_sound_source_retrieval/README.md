# FlickrSoundSourceI2VARetrieval / FlickrSoundSourceVA2IRetrieval

`create_data.py` builds both datasets from YFCC100M videos and Open Images photos. The steps are listed at its top.
`checks.py` has the model checks with their prompts, and `sources.py` the 44 sound sources that were searched; 23 are left.

- `review.csv`: Claude Opus 5.6 checked frames of the selected videos and the photos with the prompt in `review_prompt.md`.
- `decisions.csv`: says for every candidate file whether it is kept, and why not.
- `check_labels.py`: checks the final labels with Qwen3-Omni-30B, which was not used to make them.

No person checked the files.
