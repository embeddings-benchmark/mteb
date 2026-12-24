`create_data.py` builds `mteb/WikiVideoCaptionIT2VRetrieval`:

    python create_data.py WORK_DIR

The network steps read the current English Wikipedia and Wikimedia Commons, so a fresh run gives a slightly
different set. The data on the Hugging Face Hub is the frozen version, built from API responses fetched in
December 2026; re-running the offline steps (`select` onwards) on those cached responses reproduces it.
`build/articles.json` in the Hub repository lists every article the build read, with the revision id used.

`decisions.json` lists drops made by Claude Opus 5.5 (Anthropic), a vision-language model, from contact sheets of
the photos and video frames (44 videos, 42 photos and 57 queries), plus artwork-rule exceptions, files without an
author statement and authors read from Commons file pages. Each one is listed with its reason. As a check, Claude
Opus 5.6 judged 200 random final queries with the fixed prompt in `check_prompt.md` and found one that should have
been dropped (photo and video probably from the same event). No person reviewed the decisions.
