# CIRCOIT2IRetrieval

`create_data.py` builds [`mteb/CIRCOIT2IRetrieval`](https://huggingface.co/datasets/mteb/CIRCOIT2IRetrieval) from the
CIRCO validation annotations and the COCO 2017 unlabeled images. Nothing is dropped: 220 queries, 916 ground truths
and 123,403 corpus images.

`flickr_attribution.py` is optional. It looks up the Flickr author names that go into the attribution file (about
1,400 requests); run it first and pass its output to `create_data.py` with `--flickr-oembed`.
