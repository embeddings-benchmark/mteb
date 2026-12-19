# CommonsSpeciesI2VARetrieval / CommonsSpeciesVA2IRetrieval

`create_data.py` builds both datasets from Wikimedia Commons files that Wikidata links to a species; the steps are
listed at its top. `analyze.py` runs the content checks (OCR, media type, soundtrack, near-duplicates) on a GPU.

The script reads the live Wikidata and Commons, so a rebuild will not give exactly the same files. The `metadata`
config of each Hub dataset (Commons file page and sha1 of every item) is the frozen file list.

`decisions.csv` has one keep/remove row per file or near-duplicate pair that the checks flagged, and per remaining
file. No script produces it, and it cannot be regenerated exactly. The decisions were made by Claude Fable 5.2
(Claude Opus 5.5 for the last 20 files), working as a coding agent without a fixed prompt: it looked at contact sheets
of each item (8 frames per video, or the photo; pairs side by side), labelled with the species, file title, flag
reasons and OCR text, and recorded one decision and reason per row. A second model (Claude Opus 5.5) checked the
result: 0 errors in a random sample of 60 photo/video pairs, and a comparison of every file's Commons description
and categories with its Wikidata label, whose findings are the rows starting with `label:` (removed).
