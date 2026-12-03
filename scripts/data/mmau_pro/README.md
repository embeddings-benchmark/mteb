# MMAU-Pro in MTEB

`MMAUProAT2TReranking` is a multiple-choice reranking view of a subset of
[MMAU-Pro](https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro)
([paper](https://arxiv.org/abs/2508.13992), CC BY-NC 4.0). A query is one audio
clip plus a written English question. The candidates are the four answer
options of that item and exactly one is correct. The main score is accuracy at
rank one, so chance is 0.25.

## Selection rule

The source has 5,305 items. An item is kept when all of the following hold.

1. Its category is `sound`, `music`, `speech`, `sound_speech`, `sound_music`,
   `music_speech` or `sound_music_speech`.
2. It references exactly one audio file.
3. It has exactly four options, none empty, no duplicates after Unicode and
   case normalisation, and the answer string equals exactly one option.
4. Its option set is not the fixed trend template (Increase, Decrease, Remain
   constant, Not enough information).
5. The clip decodes completely, is not silent, and is at most 60 seconds long.

1,488 items are kept.

| Category | Source items | Kept |
|---|---|---|
| speech | 891 | 603 |
| sound | 1,048 | 346 |
| music | 1,418 | 391 |
| sound_speech | 88 | 78 |
| sound_music | 50 | 43 |
| music_speech | 46 | 20 |
| sound_music_speech | 7 | 7 |
| open | 625 | 0 |
| multi | 430 | 0 |
| spatial_audio | 325 | 0 |
| voice_chat | 290 | 0 |
| instruction following | 87 | 0 |

| Reason for dropping | Items |
|---|---|
| longer than 60 s | 1,628 |
| open-ended item without distractors (`open`) | 625 |
| multi-audio item (`multi`) | 430 |
| spatial item (`spatial_audio`) | 325 |
| spoken question (`voice_chat`) | 290 |
| number of options is not 4 | 239 |
| templated trend item, answer fixed by the question wording | 180 |
| no answer options (`instruction following`) | 87 |
| answer is not exactly one of the options | 13 |

Spatial items are dropped because the MTEB audio collator averages channels to
mono, which removes the cue those questions ask about. Voice-chat items are
dropped because the question is spoken inside the clip and the written text is
only a generic instruction. The duration cap keeps the `short` bucket and the
lower part of the `medium` bucket of the source (median kept clip 30 s). The
longer buckets run from 3 to 10 minutes, where most embedding models truncate.

Rule 4 removes 180 `sound` items that share one option set. In all of them a
question of the form "What trend can be observed ..." has the answer Increase
and a question of the form "If the audio is reversed ..." has the answer
Decrease, so the question text alone gives the answer. With these items a small
text embedding model that never hears the audio reached 0.32 accuracy against a
chance rate of 0.25. Without them it is at 0.27.

## Build

The source archive `data.zip` is 47.5 GB. `create_data.py` never downloads it
whole. It reads the zip central directory with HTTP range requests, reads the
WAV header of every candidate clip to estimate its duration, and then fetches
only the clips that can pass the cap (about 1.5 GB). Every fetched clip is CRC
checked and fully decoded. The audio bytes are stored unchanged.

Install the audio and development dependencies with
`uv sync --extra audio --group dev`, then run from the repository root.

```bash
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir>
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir> --push
```

The log directory receives `rows.csv` (one row per source item with the
decision, the reason and the decoded audio properties), `summary.json` (counts,
parameters, timings, pushed revision) and the rendered dataset card. The
candidate list of each query is ordered by a hash of the query and document
ids, so list position carries no label signal.

## Quality checks

`quality_checks.py` reads the pinned Hub revision without decoding audio. It
reports whether a question contains its answer text, how often question
wordings and five-word prefixes repeat, writes a fixed sample of 30 questions
for manual reading, and measures a text-only shortcut by ranking the options
against the question text alone with a small text embedding model.

```bash
python -m scripts.data.mmau_pro.quality_checks --log-dir=<log dir>
```

## Baselines

`controls.py` scores a model through `mteb.evaluate` on the task as shipped
(`matched`), with the audio column removed (`question-only`), or with every
question paired with the clip of another question (`shuffled-audio`).

```bash
python -m scripts.data.mmau_pro.controls --model=jinaai/jina-embeddings-v5-omni-nano --control=shuffled-audio --log-dir=<log dir>
```

All runs use 1,488 queries. Chance is 0.25.

| Run | Accuracy |
|---|---|
| `mteb/baseline-random-encoder` | 0.237 |
| `intfloat/multilingual-e5-small`, question only | 0.270 |
| longest option heuristic, no model | 0.296 |
| `laion/clap-htsat-fused`, question only | 0.264 |
| `laion/clap-htsat-fused`, matched | 0.300 |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | 0.288 |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 0.228 |
| `jinaai/jina-embeddings-v5-omni-nano`, matched | 0.378 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched | 0.493 |

The omni model is 12.8 points above chance with the matched clip and falls to
chance or below when the clip is shuffled or removed, so its score comes from
the audio. CLAP stays close to the longest option heuristic. The larger LCO
omni model reaches 0.493, so the task separates models by capacity and is far
from solved.
