# GlobeAudio in MTEB

`GlobeAudioAT2TReranking` turns [GlobeAudio](https://arxiv.org/abs/2606.08194)
into a multilingual audio + text to text multiple choice reranking task. The
query is a 20 to 40 second clip of natural speech together with a question
written by a native speaker in the language of the clip. The candidates are the
four original answer options of that question, and exactly one is relevant. The
evaluator ranks only those options through `top_ranked` and reports accuracy at
rank one, which equals multiple choice accuracy. Chance is 25%.

## Source and license

The source is `iNLP-Lab/GlobeAudio` at revision
`31015d8f0bbf746fb8f5f62a252b7c9ef04d22d7`. The paper states that the clips are
cut from the audio tracks of YouTube videos found through keyword search (street
interviews, news reports, lectures, livestreams, podcasts) and that native
speakers wrote every question and distractor. The source authors release the
dataset under CC BY NC 4.0, but that license can only cover what they wrote (the
questions and options), not the third party audio. The source does not list the
videos, and the rights to the recordings remain with their owners. The task
therefore declares the license as `not specified`, and the card of
`omkar334/GlobeAudio-MTEB` says the same.

## Construction

`create_data.py` reads the pinned parquet files, decides the fate of every
source row, and writes one group of retrieval configurations per language
(`<subset>-queries`, `<subset>-corpus`, `<subset>-qrels`, `<subset>-top_ranked`)
plus `metadata` and `source_rows`.

1. Whitespace in questions, options, and answers is collapsed.
2. A row is kept only if the question and all four options are non-empty, the
   options are distinct after case folding, and the answer is identical to
   exactly one option (92 rows fail).
3. Rows that offer an option saying the answer cannot be determined are dropped
   (227 rows). In Chinese this option appears in 133 rows and is never the
   answer. In Bengali the equivalent option appears in 35 rows and is never the
   answer. In English, Russian, and Thai it is the answer in 17 of 59 rows.
4. One row is kept per identical question and option set (308 rows dropped,
   172 of them Bengali). Some annotators reused a fixed question with fixed
   options, and several of those templates always have the same answer.
5. The remaining rows of each language are ordered by the SHA-256 of
   `<subset>:<row index>` and the first 333 are kept.
6. 16 bit PCM clips are stored as FLAC. Each FLAC is decoded again and compared
   with the source samples, so the audio is unchanged. Clips that the source
   stores as MP3 (132 of 1,998) are copied byte for byte.
7. The corpus of a language holds one document per distinct option string.
   Each candidate list is ordered by a hash of the query and document IDs, so
   position carries no information about the label.

| Subset | Language tag | Source rows | Retained | Audio hours |
|---|---|---|---|---|
| `en` | eng-Latn | 1,274 | 333 | 2.38 |
| `zh` | zho-Hans | 1,072 | 333 | 2.28 |
| `sg` (Singlish) | eng-Latn | 503 | 333 | 2.37 |
| `ru` | rus-Cyrl | 924 | 333 | 2.40 |
| `th` | tha-Thai | 1,145 | 333 | 2.32 |
| `bn` | ben-Beng | 719 | 333 | 2.32 |
| Total | | 5,637 | 1,998 | 14.06 |

The hub copy is 1.9 GB. All 1,998 clips are distinct, 1,986 at 48 kHz and 12 at
44.1 kHz. The source has no category column. `metadata` carries a keyword based
`question_type` (emotion or tone, counting, background sound, speaker trait,
content) that exists only to break scores down and was not validated.

```bash
uv sync --extra audio --extra image --group dev
# text columns only: applies every filter and prints the selection statistics
uv run --no-sync python scripts/data/globeaudio/create_data.py
# full build and upload (12.5 GB download)
uv run --no-sync python scripts/data/globeaudio/create_data.py --audio --push --repo-id=USER/GlobeAudio-MTEB --public
# decode every uploaded clip and check the tables
uv run --no-sync python scripts/data/globeaudio/verify_hub.py
```

Every script writes a per row log and a `summary.json` under
`results/globeaudio/<script name>`.

## Shortcut checks and baselines

`evaluate.py` scores the task through `mteb.evaluate` and writes per query
results. Four controls share the same candidates and qrels. `matched` is the
real task. `question-only` removes the audio column. `shuffled-audio` pairs each
question with the clip of another question of the same language (seed 42).
`no-question` replaces every question by an empty string, so the query carries
only the clip.

| Run | Correct | All | en | zh | sg | ru | th | bn |
|---|---|---|---|---|---|---|---|---|
| Chance | | 25.00 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 |
| `mteb/baseline-random-encoder`, matched | 483 / 1998 | 24.17 | 25.5 | 24.3 | 22.5 | 23.4 | 22.8 | 26.4 |
| `intfloat/multilingual-e5-small`, question only | 565 / 1998 | 28.28 | 31.8 | 28.5 | 35.1 | 28.8 | 20.7 | 24.6 |
| `laion/clap-htsat-fused`, question only | 514 / 1998 | 25.73 | 24.0 | 30.0 | 25.2 | 23.4 | 23.4 | 28.2 |
| `laion/clap-htsat-fused`, shuffled audio | 545 / 1998 | 27.28 | 24.6 | 31.2 | 30.3 | 24.9 | 26.4 | 26.1 |
| `laion/clap-htsat-fused`, no question | 483 / 1998 | 24.17 | 20.1 | 27.9 | 25.2 | 24.6 | 20.4 | 26.7 |
| `laion/clap-htsat-fused`, matched | 506 / 1998 | 25.33 | 22.2 | 29.7 | 28.5 | 25.8 | 22.2 | 23.4 |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | 594 / 1998 | 29.73 | 31.8 | 30.9 | 35.7 | 26.4 | 26.1 | 27.3 |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 512 / 1998 | 25.63 | 28.8 | 27.6 | 24.6 | 27.0 | 24.6 | 21.0 |
| `jinaai/jina-embeddings-v5-omni-nano`, no question | 734 / 1998 | 36.74 | 42.9 | 41.1 | 36.0 | 45.6 | 28.2 | 26.4 |
| `jinaai/jina-embeddings-v5-omni-nano`, matched | 714 / 1998 | 35.74 | 40.2 | 40.5 | 34.2 | 45.0 | 27.9 | 26.4 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, question only | 678 / 1998 | 33.93 | 40.5 | 33.9 | 42.6 | 32.4 | 26.1 | 27.9 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, shuffled audio | 668 / 1998 | 33.43 | 36.6 | 34.8 | 41.7 | 32.7 | 24.9 | 29.7 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched | 1039 / 1998 | 52.00 | 56.5 | 54.4 | 58.0 | 68.5 | 40.8 | 33.9 |

One standard error is about 1.0 point for all 1,998 queries and about 2.5
points for one language.

The matched clip drives the score. The LCO omni model reaches 52.00% with the
matched clip and falls to 33.43% with a shuffled clip and 33.93% without a
clip. The Jina omni model reaches 35.74% and falls to 25.63% and 29.73%. CLAP
is an environmental sound model without speech recognition and stays at chance
in every setting, as expected for questions about spoken content.

The questions alone are not free of signal. Text encoders score 28% to 34%
without audio, 3 to 9 points above chance, most of it in Singlish (35% to 43%)
and English (32% to 41%). The cause is visible in the static checks: the answer
is the unique longest option for 41.4% of the Singlish and 30.9% of the English
queries, against 25% expected. The answer string occurs inside the question for
2 of 1,998 queries. After hashing, the answer sits at candidate positions 0 to
3 for 516, 495, 496, and 491 queries. The Jina model scores the same with and
without the question (36.74% against 35.74%), so it matches clip content to
option text and does not use the question.

Thai and Bengali are hard for both omni models. Jina is at chance there and LCO
reaches 40.8% and 33.9%.

Accuracy by keyword question type:

| Run | content (1,428) | emotion or tone (206) | counting (149) | background sound (185) | speaker trait (30) |
|---|---|---|---|---|---|
| Jina omni nano, question only | 29.6 | 33.0 | 26.8 | 27.0 | 46.7 |
| Jina omni nano, matched | 37.3 | 35.4 | 22.1 | 35.1 | 36.7 |
| LCO omni 3B, question only | 33.6 | 42.2 | 30.2 | 28.6 | 43.3 |
| LCO omni 3B, matched | 53.2 | 53.9 | 38.9 | 49.7 | 63.3 |

Emotion and tone questions are the most guessable from text (42.2% for LCO
without audio). The clip adds 11.7 points for LCO and nothing measurable for
the small Jina model. Counting questions are at chance for Jina and gain 8.7
points for LCO.

All model runs used one NVIDIA L4 GPU per model with batch size 4. The random
encoder ran locally. Model revisions are the ones pinned in MTEB.

```bash
uv run --no-sync python scripts/data/globeaudio/evaluate.py
uv run --no-sync python scripts/data/globeaudio/evaluate.py --model=intfloat/multilingual-e5-small --control=question-only
# needs the peft extra and runs the model's remote code
uv run --no-sync python scripts/data/globeaudio/evaluate.py --model=jinaai/jina-embeddings-v5-omni-nano --control=matched --batch-size=4
```
