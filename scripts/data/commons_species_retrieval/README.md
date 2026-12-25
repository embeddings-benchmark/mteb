# CommonsSpeciesI2VRetrieval / CommonsSpeciesV2IRetrieval

`create_data.py` builds both datasets from Wikimedia Commons files that Wikidata links to a species. The steps are
listed at its top. `analyze.py` finds burned-in text, drawings and near-duplicates, and needs a GPU.

The script reads the current Wikidata and Commons, so a new run gives slightly different files. The `metadata` config
on the Hugging Face Hub lists the files that were used.

`decisions.csv` says for each file or near-duplicate pair whether it is kept. Claude Opus 5.6 decided this with the
prompt in `review_prompt.md`. Rows with the code `label` were removed because the Commons page names another species,
doubts the identification, or names a second species in the video. No person checked the files.
