# MMAR in MTEB

`MMARAT2TReranking` turns [MMAR](https://arxiv.org/abs/2505.13032) into an
audio + text to text multiple choice reranking task. The query is a real world
audio clip (speech, sound, music, or a mix) together with a written question.
The candidates are the original answer options of that question, and exactly
one is relevant. The evaluator ranks only those options through `top_ranked`
and reports accuracy at rank one, which equals the multiple choice accuracy of
the source benchmark.

## Source and license

The source is `BoJack/MMAR` at revision
`3bd051123480e80d273ae9e8e9f1653f49010ac7`, released under CC BY NC 4.0. The
clips are excerpts of YouTube and Bilibili videos. The converted dataset keeps
the same license and stores the source URL and timestamp of every clip in its
`metadata` configuration.

## Construction

`create_data.py` downloads the pinned metadata and audio archive, validates
every row, and writes the standard retrieval configurations (`queries`,
`corpus`, `qrels`, `top_ranked`) plus `metadata` and `exclusions`.

1. Whitespace in questions, options, and answers is collapsed. Empty options
   are removed (4 rows had one empty trailing option).
2. A row is kept only if its answer is identical to exactly one option, no two
   options are equal after case folding, and the audio decodes completely.
3. Each clip is stored as FLAC at the source sample rate and channel count.
   The FLAC bytes are decoded again and compared with the source samples, so
   the audio is unchanged.
4. The corpus holds one document per distinct answer string. The document ID
   is a hash of the text. Each candidate list is ordered by a hash of the query
   and document IDs, so position carries no information about the label.

995 of the 1,000 source items are retained. Five are dropped. Two list several
options as the answer (`BV1NtQuYTELJ_00-00-00_00-00-26`,
`BV1mifMY4Ebq_00-02-41_00-03-10`). Three have an answer string that matches no
option (`BV1NX4y1p7Xq_00-33-16_00-33-45`, `BV16j411E7Z9_00-00-13_00-00-34`,
`BV1P4411677K_0-00_0-20`).

| Property | Value |
|---|---|
| Queries | 995 |
| Distinct answer documents | 2,684 |
| Options per query | 171 with two, 9 with three, 815 with four |
| Chance accuracy (mean of 1 / options) | 29.37% |
| Audio | 5.50 hours, clips of 3 to 56 seconds, median 20 seconds |
| Spoken languages | en 567, zh 107, ja 10, ko 6, it 3, de 2, fr 2, es 1, ru 1, none 318 |

The `language` field of the source is the spoken language of the clip. The
questions and options are written in English, except for one item in Chinese.

```bash
uv sync --extra audio --extra image --group dev
# metadata only: validates rows and prints statistics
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
| `mteb/baseline-random-encoder` | 289 / 995 | 29.05% |
| `intfloat/multilingual-e5-small`, question only | 287 / 995 | 28.84% |
| `sentence-transformers/all-MiniLM-L6-v2`, question only | 271 / 995 | 27.24% |
| `laion/clap-htsat-fused`, question only | 277 / 995 | 27.84% |
| `laion/clap-htsat-fused`, shuffled audio | 311 / 995 | 31.26% |
| `laion/clap-htsat-fused`, matched audio | 325 / 995 | 32.66% |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | 272 / 995 | 27.34% |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 295 / 995 | 29.65% |
| `jinaai/jina-embeddings-v5-omni-nano`, matched audio | 399 / 995 | 40.10% |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched audio | 496 / 995 | 49.85% |

Question text alone does not beat chance with any of the four encoders, so
the options cannot be picked from the wording of the question. The gold answer
string occurs inside the question for 61 queries, and for 45 of them another
option occurs there as well (questions of the form "A or B"). The gold answer
is the unique longest option for 23.0% of queries and the unique shortest for
22.7%, both below chance.

The Jina omni model encodes the clip and the question jointly. It reaches
40.10% with the matched clip, 10.7 points above chance, and falls back to
chance when the clip is shuffled or removed. The score therefore comes from
the audio. CLAP sums separate audio and text embeddings. Its matched score is
3.3 points above chance and 1.4 points above its own shuffled audio control,
which is within sampling noise for 995 queries (one standard error is about
1.4 points). The larger LCO omni model reaches 49.85%, so the task separates
models by capacity and is far from solved.

The LCO run used one NVIDIA L4 GPU. All other runs were local on Apple silicon.
Model revisions are the ones pinned in MTEB.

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
