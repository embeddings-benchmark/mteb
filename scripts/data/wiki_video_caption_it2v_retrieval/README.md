# WikiVideoCaptionIT2VRetrieval

    python create_data.py WORK_DIR

The script reads the current English Wikipedia and Wikimedia Commons, so a new run gives a slightly different set. The
data on the Hugging Face Hub is the frozen version from December 2026, and `build/articles.json` there lists the
articles with their revision ids.

`decisions.json` lists the files and queries that Claude Opus 5.5 removed after looking at the photos and video frames,
with the reason for each. It also holds a few licence and author corrections. Claude Opus 5.6 checked 200 of the final
queries with the prompt in `check_prompt.md`. No person checked them.
