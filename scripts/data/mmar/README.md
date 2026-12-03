# MMAR in MTEB

`MMARAT2TReranking` turns [MMAR](https://arxiv.org/abs/2505.13032) into an
audio + text to text multiple choice reranking task. The query is a real world
audio clip (speech, sound, music, or a mix) together with a written question.
The candidates are the original answer options of that question, and exactly
one is relevant. The evaluator ranks only those options through `top_ranked`
and reports accuracy at rank one, which equals the multiple choice accuracy of
the source benchmark.

## Source and license

The task reads two pinned sources published by the MMAR authors.

| Part | Source | Pin |
|---|---|---|
| Questions, options, answers | `MMAR-meta.jsonl` in the GitHub repository `ddlBoJack/MMAR` | commit `a355584b33638e48462c817a7c001db1c54f6eb2`, SHA-256 `1c9a343e7bebf1037482b935c54eacd43cc63df7b2c668724b5560caf1f84fad` |
| Audio | `mmar-audio.tar.gz` in the Hub dataset `BoJack/MMAR` | revision `3bd051123480e80d273ae9e8e9f1653f49010ac7` |

The Hub dataset also ships a metadata file (`MMAR-meta.json`, May 2025). The
GitHub file is newer (February 2026). Both list the same 1,000 item IDs,
audio paths, and questions. The GitHub file corrects the answer of five items
and removes trailing whitespace from the options of one more. The build
therefore takes the text from GitHub and reads the Hub metadata only to check
that IDs and audio paths agree.

The GitHub file adds three fields per item (`cue`, `rubric`, `thinking`). They
describe the answer, so the build discards them when it reads the file, and
they are not part of the converted dataset.

The Hub dataset is released under CC BY NC 4.0. The GitHub repository has no
license file and its README states no license, so the converted dataset keeps
the CC BY NC 4.0 terms of the Hub release by the same authors. The clips are
excerpts of YouTube and Bilibili videos. The converted dataset stores the
source URL and timestamp of every clip in its `metadata` configuration.

## Construction

`create_data.py` downloads the pinned metadata and audio archive, validates
every row, and writes the standard retrieval configurations (`queries`,
`corpus`, `qrels`, `top_ranked`) plus `metadata`. An `exclusions`
configuration is written only when a row is dropped.

1. The SHA-256 of the GitHub metadata is verified. Its IDs and audio paths
   must equal those of the Hub metadata, and the extracted archive must hold
   exactly one file per item.
2. Whitespace in questions, options, and answers is collapsed. Empty options
   are removed (4 rows had one empty trailing option).
3. A row is kept only if its answer is identical to exactly one option, no two
   options are equal after case folding, and the audio decodes completely.
4. Each clip is stored as FLAC at the source sample rate and channel count.
   The FLAC bytes are decoded again and compared with the source samples, so
   the audio is unchanged.
5. The corpus holds one document per distinct answer string. The document ID
   is a hash of the text. Each candidate list is ordered by a hash of the query
   and document IDs, so position carries no information about the label.

All 1,000 source items pass these checks, so no row is dropped.

Hub revision `622345e336d2b087be3a32d0f2889a9aa087f0ef` was built from the
older Hub metadata and held 995 queries. Five items failed the answer check
there. Two listed several options as the answer
(`BV1NtQuYTELJ_00-00-00_00-00-26`, `BV1mifMY4Ebq_00-02-41_00-03-10`) and three
had an answer string that matched no option
(`BV1NX4y1p7Xq_00-33-16_00-33-45`, `BV16j411E7Z9_00-00-13_00-00-34`,
`BV1P4411677K_0-00_0-20`). The GitHub metadata gives each of them a single
answer that equals one option, so the current revision includes them. The
other 995 queries are unchanged (same question, candidates, relevant document,
and audio bytes). Rows follow the order of the GitHub file.

| Property | Value |
|---|---|
| Queries | 1,000 |
| Distinct answer documents | 2,703 |
| Options per query | 172 with two, 9 with three, 818 with four, 1 with six |
| Chance accuracy (mean of 1 / options) | 29.37% |
| Audio | 5.54 hours, clips of 3 to 56 seconds, median 20 seconds |
| Spoken languages | en 569, zh 107, ja 10, ko 6, de 3, it 3, fr 2, es 1, ru 1, none 320 |

The `language` field of the source is the spoken language of the clip. The
questions and options are written in English, except for one item in Chinese.

```bash
uv sync --extra audio --extra image --group dev
# metadata only (3 MB from GitHub, 0.7 MB from the Hub): validates rows and prints statistics
uv run --no-sync python scripts/data/mmar/create_data.py
# full build and upload (3 GB download, about 10 GB of free disk)
uv run --no-sync python scripts/data/mmar/create_data.py \
  --work-dir /path/to/work --download-audio --push --repo-id USER/MMAR-MTEB
```

Every run writes `rows.jsonl` (one decision per source row) and `summary.json`
to `results/mmar/create_data`.

## Shortcut checks and baselines

`evaluate.py` scores the task through `mteb.evaluate` and writes per query
results. Three controls share the same questions, candidates, and qrels.
`matched` is the real task. `question-only` removes the audio column, so only
the question text is encoded. `shuffled-audio` pairs each question with the
clip of another question (seed 42).

| Run | Correct | Accuracy |
|---|---|---|
| Chance (mean of 1 / options) | | 29.37% |
| `mteb/baseline-random-encoder` | 290 / 1,000 | 29.00% |
| `intfloat/multilingual-e5-small`, question only | 289 / 1,000 | 28.90% |
| `sentence-transformers/all-MiniLM-L6-v2`, question only | 272 / 1,000 | 27.20% |
| `laion/clap-htsat-fused`, question only | 279 / 1,000 | 27.90% |
| `laion/clap-htsat-fused`, shuffled audio | 310 / 1,000 | 31.00% |
| `laion/clap-htsat-fused`, matched audio | 327 / 1,000 | 32.70% |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | 274 / 1,000 | 27.40% |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 288 / 1,000 | 28.80% |
| `jinaai/jina-embeddings-v5-omni-nano`, matched audio | 404 / 1,000 | 40.40% |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched audio | 497 / 1,000 | 49.70% |

Question text alone does not beat chance with any of the four encoders, so
the options cannot be picked from the wording of the question. The gold answer
string occurs inside the question for 62 queries, and for 46 of them another
option occurs there as well (questions of the form "A or B"). The gold answer
is the unique longest option for 23.2% of queries and the unique shortest for
22.6%, both below chance.

The Jina omni model encodes the clip and the question jointly. It reaches
40.40% with the matched clip, 11.0 points above chance, and falls back to
chance when the clip is shuffled or removed. The score therefore comes from
the audio. CLAP sums separate audio and text embeddings. Its matched score is
3.3 points above chance and 1.7 points above its own shuffled audio control,
which is within sampling noise for 1,000 queries (one standard error of a
single score is about 1.4 points). The larger LCO omni model reaches 49.70%,
so the task separates
models by capacity and is far from solved.

The random encoder ran locally. All other runs used one NVIDIA L4 GPU with
batch size 4. Model revisions are the ones pinned in MTEB. All scores are for
Hub revision `aba358631f437fec3692358caae18acdd6bfb780`.

```bash
uv run --no-sync python scripts/data/mmar/evaluate.py
uv run --no-sync python scripts/data/mmar/evaluate.py \
  --model intfloat/multilingual-e5-small --control question-only
uv run --no-sync python scripts/data/mmar/evaluate.py \
  --model laion/clap-htsat-fused --control matched
# needs the peft extra and runs the model's remote code
uv run --no-sync python scripts/data/mmar/evaluate.py \
  --model jinaai/jina-embeddings-v5-omni-nano --control matched --batch-size 4
```
