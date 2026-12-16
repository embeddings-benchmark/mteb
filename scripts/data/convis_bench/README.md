# ConViS-Bench video + text to video reranking

`create_data.py` builds `ConViSBenchVT2VReranking` (`mteb/tasks/reranking/eng/convis_bench.py`).

## Source

| | |
|---|---|
| Paper | [ConViS-Bench: Estimating Video Similarity Through Semantic Concepts](https://arxiv.org/abs/2509.19245), NeurIPS 2025 Datasets and Benchmarks |
| Ratings and clips | `bliberatori/ConViS-Bench`, revision `8fa5ed88078134095103ac43461922697e8a1079`, ungated, CC BY-NC 4.0 |
| Candidate sets | `human_annotations/to_be_ranked.json` of `benedettaliberatori/convisbench`, commit `b8fa4ef6982d550a0d082f59785a434477619279` |
| Content | 543 clips (trimmed from FineVideo, CC BY 4.0), 610 rated pairs, about six raters per pair, 1 to 5 scale, five concepts |

## What the paper does and what is released

Section 5.3 of the paper ranks four candidate clips per anchor for 133 anchors and four concepts (532 orderings), and reports recall, precision and F1 at rank 1. The anchors and their four candidates are released in `to_be_ranked.json`. The final rankings (`human_annotations/ranked.json`, read by the paper's metric script) are not. All clips of the sets are among the 543 released clips. For 54 sets all four anchor and candidate pairs have a released rating, for the other 79 sets three of four.

The relevant candidates are therefore derived from the released pair ratings, and scores are not comparable with Table 4 of the paper.

## Construction

| Choice | Value | Reason |
|---|---|---|
| Sets | The 54 paper sets with four rated candidates (`--sets=full`) | Same four candidate format as the paper, so a random ranking scores close to the paper's 0.25 |
| Concepts | main action, main subjects, main objects, location | As in the paper, order of actions is left out |
| Query | Anchor clip plus the concept name, lower case | The only text the benchmark defines |
| Relevant | The candidate with the highest mean rating for the concept. On an exact tie all tied candidates are relevant | The paper's metric script counts a hit when the model's top candidate is in the set of top ranked candidates, ties included. No tolerance is used |
| Dropped | Queries where all candidates tie (none occur) | Nothing to rank |
| Candidate order | Hash of the ids | No position information |
| Main score | `hit_rate_at_1` | The paper's R@1 |
| Video | 240 px height, H.264 CRF 23, original frame rate and length, AAC mono 64k audio kept | Smaller frames keep model encoding cheap |

| | `--sets=full` (shipped) | `--sets=rated` |
|---|---|---|
| Anchors | 54 | 133 |
| Queries | 216 | 532 |
| Candidates per query | 4 | 4 (216 queries), 3 (316 queries) |
| Relevant per query | 1 (207), 2 (9) | 1 (505), 2 (27) |
| Corpus clips | 159 | 274 |
| Expected hit rate at 1 of a random ranking | 0.2604 | 0.3150 |

The expected chance is the mean over queries of relevant over candidates: (207 x 1/4 + 9 x 2/4) / 216 = 0.2604 for the shipped sets.

`--sets=rated` keeps the paper's query count (532) but 59% of its queries have three candidates, so chance moves away from the paper's. It is kept as an option and its scores are reported below for comparison.

## Results

Hit rate at 1 on the test split. Intervals are 95% and come from resampling anchors, because the four queries of one anchor share their video and candidates. `contrast` is the subset of queries (168 of 216) for which another concept of the same anchor has no relevant clip in common. Models ran on a Modal L4. The 54 set scores of the matched model runs are the 54 set subset of the 133 set run (same queries and candidates).

| Run | 54 full sets (shipped) | contrast | 133 rated sets |
|---|---|---|---|
| Chance (expected) | 0.260 | 0.263 | 0.315 |
| `mteb/baseline-random-encoder` | 0.282 [0.213, 0.356] | 0.262 | 0.303 |
| Mean human rating over the four concepts (ignores the concept, uses the ground truth ratings) | 0.671 | | 0.697 |
| Human rating of another concept | 0.492 | | 0.546 |
| `jinaai/jina-embeddings-v5-omni-nano` | 0.403 [0.319, 0.486] | 0.381 | 0.468 [0.410, 0.526] |
| same, concept text removed | 0.398 | 0.369 | |
| `LCO-Embedding/LCO-Embedding-Omni-3B` | 0.454 [0.370, 0.542] | 0.375 | 0.524 [0.470, 0.581] |
| same, concept text removed | 0.491 [0.407, 0.574] | 0.417 | |
| same, concept name swapped for another | 0.486 | 0.417 | |
| same, query video removed (concept name only) | 0.250 [0.194, 0.306] | 0.280 | |

Without the query video the score falls to chance, so the video is needed. Removing or swapping the concept name does not lower the scores of the current models: they retrieve the overall most similar clip. A concept blind ranking by the human ratings reaches 0.67, so a model that ignores the concept is capped well below 1, and the concept name has to be used to go further.

## Reproduce

```bash
uv run --no-sync python scripts/data/convis_bench/create_data.py  # statistics only
uv run --no-sync python scripts/data/convis_bench/create_data.py --media --work-dir=/path/with/4GB/free --save-dir=/path/to/out
huggingface-cli upload <user>/ConViS-Bench-MTEB /path/to/out . --repo-type=dataset --delete="*.parquet"
```

Each run writes `queries.jsonl`, `videos.jsonl` and `summary.json` to `--log-dir`.
