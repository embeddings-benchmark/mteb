# ViQuAE in MTEB

`ViQuAEIT2ITRetrieval` turns [ViQuAE](https://doi.org/10.1145/3477495.3531753)
(Lerner et al., SIGIR 2022) into an image + text to image + text retrieval
task. Each query is a photo of a named entity together with a question in
which the entity name was replaced by a reference such as "this singer". The
corpus holds 100-word Wikipedia passages, each paired with the main image of
its article. The relevant passages are the passages of the entity's article
that contain the answer.

## Sources

All sources are pinned in `create_data.py`.

| Part | Source | Revision | License |
|---|---|---|---|
| Questions (test split) | HF `PaulLerner/viquae_dataset` | `779bec48cd16da60a0f217c39cb6b57f16cbc06b` | CC BY 4.0 |
| Question photos | HF `PaulLerner/viquae_images` | `0f9179e71a05d365e485aeefe07f19d041d7e76c` | CC BY 4.0 (card), Wikimedia Commons files |
| Knowledge base (1.5M articles) | HF `PaulLerner/viquae_wikipedia` | `003b63177d1d4a2865d1e437b7a84817e42bb32d` | CC BY 3.0 (card), Wikipedia text |
| Passages (11.9M) | HF `PaulLerner/viquae_v4-alpha_passages` | `2bdb54008f1d1095084b28f07f284f55c1b48ef2` | same as the KB |
| Article images | HF `PaulLerner/viquae_all_images` | `800a1b34736e3f105621b578e15cc7de2a834eb8` | CC BY 4.0 (card), Wikimedia Commons files |
| Official qrels and DPR+CLIP test run | GitHub `PaulLerner/ViQuAE`, `experiments/ir/` | `15c15acb91e1d476e4b869e5c13e8d1471f586b8` | MIT |

The passages were made by the authors (`experiments/passages/config.json`):
disjoint 100-word passages that keep sentence boundaries, with the article
title prepended as `title [SEP] text`. The task stores them as `title` and
text on two lines. The task is tagged `cc-by-sa-3.0`, the license of the
Wikipedia text it contains.

## Construction

1. **Queries.** The 1,257 test questions. The query text is the `input` field
   (the question with the entity removed), the query image is the question
   photo. The original question, which names the entity, is not used.
2. **Gold article.** The KB article whose Wikidata ID equals the question's
   `wikidata_id`. 20 questions are dropped because their entity has no
   article with passages in the KB.
3. **Relevance.** The authors publish qrels for every test question
   (`all_qrels.json`): passages anywhere in the KB that contain the answer or
   one of its aliases. Those qrels mix passages about the entity with passages
   that only share the answer string (for instance any passage mentioning
   "Alaska"). The task keeps the intersection with the passages of the gold
   article, so a relevant passage both comes from the entity's article and
   contains the answer. 9 questions have no such passage and are dropped. As a
   check, 99.95% of the kept relevant passages contain a normalized answer
   alias in their text.
4. **Corpus** (`select`, then `corpus_rule` in `write`). The full KB has
   11.9M passages and 1.42M distinct images, too many for an image + text
   benchmark (see below). The corpus is chosen by a rule, with no sampling and
   no cap of our own:
   - every passage of every gold article (62,145 passages of 929 articles).
     They share the title and the image of the relevant passages, so they are
     the hardest negatives;
   - every passage that the authors' DPR+CLIP cross-modal test run retrieves
     for a query, at the run's full depth of 100 per question (70,920
     passages from other articles). Passages that appear in the official
     qrels of any question are left out: they contain an answer string, so
     they could answer the question and would be false negatives (about 10k
     of the 81.5k run passages from other articles).
   `select` builds this from the 1,228 queries left after steps 1 to 3, and
   `write` keeps the part that belongs to the 1,217 final queries. This is the
   same kind of pooling as the MTEB HardNegatives tasks (top 250 of several
   retrievers), with the authors' own published run as the only system. The
   corpus is shuffled with a fixed seed (order only).
5. **Why not the full KB, or full articles of the run.** Sizes measured on the
   build (`results/viquae/analysis/corpus.json` in the contribution worktree):

   | Option | Passages | Distinct images | Parquet size |
   |---|---|---|---|
   | Full KB | 11,885,968 | 1,423,238 | about 950 GB |
   | Gold articles plus every article in the run | 660,811 | 20,050 | about 53 GB |
   | Gold articles plus run passages (this task) | 133,065 | 17,196 | 10.5 GB |
   | Gold articles only | 62,145 | 929 | about 5 GB |

   Images are stored once per passage, about 80 KB each. The second row is
   counted on the 1,228 queries of `select`, the last two on the final
   queries.
6. **Images.** Article images are extracted from the split archive of all KB
   images (about 113 GB, streamed and never stored), question photos from the
   question image archive. JPEG, PNG and WebP RGB files keep their bytes,
   anything else (and any PNG with text chunks or an ICC profile) is converted
   to RGB PNG (transparency on white). Images with more than 8 bits per sample
   (modes `I;16`, `I` and `F`) are scaled to 8 bits first: `convert("RGB")`
   clips them at 255, which turned 16-bit grayscale photos such as the one of
   Curtis Mayfield white. 3 of the 17,269 article images are 16-bit, no
   question photo is. Images with a side above 2048 pixels are downscaled (1
   in the final build).
7. **Leak checks on images.** A query is dropped when its photo is the gold
   article's image: same Commons file name, same bytes, or an average hash
   (16x16) within 10 bits.
8. **Decode check** (`verify`). Every stored image is opened with Pillow's
   default limits: 1,217 query and 133,065 corpus images, 0 failures. A scan of the 17,196 distinct corpus images
   for pure black or white (or near uniform) images finds one, the black flag
   of the Abbasid Caliphate (a 1-bit source image that is black), so no image
   is blank because of the conversion.

## Result

| | count |
|---|---|
| Test questions | 1,257 |
| Dropped: entity without a KB article with passages | 20 |
| Dropped: no official relevant passage in the entity article | 9 |
| Dropped: query photo near duplicate of the article image | 11 |
| Queries | 1,217 |
| Corpus passages | 133,065 (13,326 relevant, 48,819 other gold article passages, 70,920 run passages) |
| Distinct articles (and images) in the corpus | 17,361 (17,196 images) |
| Qrels (all score 1) | 14,290, 11.7 per query on average |

No query photo is the same Commons file as, or byte identical to, its
article image. Images that are converted to PNG lose their metadata; this
matters for some Commons PNGs whose text chunks or ICC profiles are several MB,
which Pillow refuses to open with its default limits.

Every corpus row carries the bytes of its article image, so an image is
stored once per passage. The dataset is about 10.6 GB (corpus 10.5 GB in 27
shards, queries 96 MB).

## Usage

The build needs about 30 GB of disk, so it ran on a Modal CPU container
(`results/viquae/modal/build.py` in the contribution worktree, not part of the
repository):

    uv run python scripts/data/viquae/create_data.py --work=work/viquae --out=work/viquae/ViQuAEIT2ITRetrieval --stages=select,images,write,verify

Statistics and upload, loading the folder through the task:

    task = mteb.get_task("ViQuAEIT2ITRetrieval")
    task.metadata.dataset = {"path": "work/viquae/ViQuAEIT2ITRetrieval", "revision": "main"}
    task.calculate_descriptive_statistics(overwrite_results=True)
    task.push_dataset_to_hub("omkar334/ViQuAEIT2ITRetrieval_133k")
