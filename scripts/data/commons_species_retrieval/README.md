# CommonsSpeciesI2VARetrieval / CommonsSpeciesVA2IRetrieval

`create_data.py` builds both datasets from Wikimedia Commons files that Wikidata links to a species; the steps are
listed at its top. `analyze.py` runs the content checks (OCR, media type, soundtrack, near-duplicates) on a GPU.

`decisions.csv` has one row per file or near-duplicate pair that the checks flagged, with the decision taken after
looking at it. Rows whose reason starts with `label:` are files whose own Commons description contradicts or does not
support the Wikidata species label.
