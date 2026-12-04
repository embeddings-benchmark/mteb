# MMAU-Pro in MTEB

Two tasks give a multiple-choice reranking view of
[MMAU-Pro](https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro)
([paper](https://arxiv.org/abs/2508.13992), CC BY-NC 4.0). A query is one audio
clip plus a written English question. The candidates are the four answer
options of that item and exactly one is correct. The main score is accuracy at
rank one, so chance is 0.25.

| Task | Hub dataset | Clips | Queries | Audio |
|---|---|---|---|---|
| `MMAUProAT2TReranking` | `omkar334/MMAU-Pro-AT2T-Reranking-Full` | 2 s to 10 min | 3,116 | 126.4 hours, 20.4 GB |
| `MMAUProMiniAT2TReranking` | `omkar334/MMAU-Pro-AT2T-Reranking` | at most 60 s | 1,488 | 12.5 hours, 1.4 GB |

`MMAUProAT2TReranking` is the full version. `MMAUProMiniAT2TReranking` is the
60 s version, a subset of it. The two tasks share every selection rule except
the duration cap. The 1,488 queries of the mini task are all part of the full
one, with the same ids, questions, options and decoded audio samples.

## Selection rule

The source has 5,305 items. An item is kept when all of the following hold.

1. Its category is `sound`, `music`, `speech`, `sound_speech`, `sound_music`,
   `music_speech` or `sound_music_speech`.
2. It references exactly one audio file.
3. It has exactly four options, none empty, no duplicates after Unicode and
   case normalisation, and the answer string equals exactly one option.
4. Its option set is not the fixed trend template (Increase, Decrease, Remain
   constant, Not enough information).
5. The clip decodes completely and is not silent. No clip failed this rule.
6. Only for `MMAUProMiniAT2TReranking`: the clip is at most 60 seconds long.

Rules 1 to 5 keep 3,116 items, which is the full version. Rule 6 keeps 1,488 of
them.

| Category | Source items | Full | At most 60 s |
|---|---|---|---|
| music | 1,418 | 1,340 | 391 |
| speech | 891 | 817 | 603 |
| sound | 1,048 | 785 | 346 |
| sound_speech | 88 | 85 | 78 |
| sound_music | 50 | 44 | 43 |
| music_speech | 46 | 38 | 20 |
| sound_music_speech | 7 | 7 | 7 |
| open | 625 | 0 | 0 |
| multi | 430 | 0 | 0 |
| spatial_audio | 325 | 0 | 0 |
| voice_chat | 290 | 0 | 0 |
| instruction following | 87 | 0 | 0 |
| Total | 5,305 | 3,116 | 1,488 |

| Reason for dropping | Items | Applies to |
|---|---|---|
| open-ended item without distractors (`open`) | 625 | both |
| multi-audio item (`multi`) | 430 | both |
| spatial item (`spatial_audio`) | 325 | both |
| spoken question (`voice_chat`) | 290 | both |
| number of options is not 4 | 239 | both |
| templated trend item, answer fixed by the question wording | 180 | both |
| no answer options (`instruction following`) | 87 | both |
| answer is not exactly one of the options | 13 | both |
| longer than 60 s | 1,628 | 60 s version only |

## What the full version covers

"Full" means every source item that can be scored as a four-way choice from one
clip and a written question. Nothing is dropped for length, size or cost. The
2,189 items that are still excluded fall into three groups.

- 1,757 items in five source categories that this task format cannot express.
  `open` (625) has no distractors, `instruction following` (87) has no options,
  `multi` (430) needs two or three clips per question, `voice_chat` (290) has
  the question spoken inside the clip, and `spatial_audio` (325) asks about
  cues that the mono downmix of the MTEB audio collator removes.
- 252 items in the kept categories whose options do not fit a four-way choice.
  239 have a different number of options (between 1 and 11) and 13 have an answer
  string that is not exactly one of the options. Keeping them would change the
  chance level per query or need a guessed gold label.
- 180 templated trend items, which leak the answer through the question (see
  below).

Spatial items are dropped because the MTEB audio collator averages channels to
mono, which removes the cue those questions ask about. Voice-chat items are
dropped because the question is spoken inside the clip and the written text is
only a generic instruction. The duration cap of the 60 s version keeps the
`short` bucket and the lower part of the `medium` bucket of the source (median
kept clip 30 s). The longer buckets run from 3 to 10 minutes, where most
embedding models truncate.

## Duration distribution of the full version

| Clip duration | Queries | Hours of audio | Stored GB |
|---|---|---|---|
| at most 60 s | 1,492 | 12.6 | 0.9 |
| 60 s to 3 min | 628 | 20.9 | 2.0 |
| over 3 min | 996 | 92.9 | 17.5 |
| Total | 3,116 | 126.4 | 20.4 |

| Category | at most 60 s | 60 s to 3 min | over 3 min |
|---|---|---|---|
| music | 391 | 422 | 527 |
| speech | 607 | 125 | 85 |
| sound | 346 | 72 | 367 |
| sound_speech | 78 | 2 | 5 |
| sound_music | 43 | 0 | 1 |
| music_speech | 20 | 7 | 11 |
| sound_music_speech | 7 | 0 | 0 |

Clip length is 2 s at the shortest, 72 s at the median, 146 s on average and
600 s at the longest. The first bucket holds 1,492 queries and the 60 s version
1,488, because four clips are a fraction of a millisecond longer than 60 s and
round to 60.000 s in the metadata. 2,653 clips are sampled at 16 kHz, 425 at
48 kHz and 38 at 44.1 kHz. 431 are stereo. The `metadata` config of both Hub
datasets carries `duration_seconds` and `category` per query id, which is what
`controls.py` uses to break scores down.

Rule 4 removes 180 `sound` items that share one option set. In all of them a
question of the form "What trend can be observed ..." has the answer Increase
and a question of the form "If the audio is reversed ..." has the answer
Decrease, so the question text alone gives the answer. With these items a small
text embedding model that never hears the audio reached 0.32 accuracy against a
chance rate of 0.25. Without them it is at 0.27.

## Build

The source archive `data.zip` is 47.5 GB. `create_data.py` never downloads it
whole. It reads the zip central directory with HTTP range requests and fetches
single members. Every fetched clip is CRC checked and fully decoded.

Install the audio and development dependencies with
`uv sync --extra audio --group dev`, then run from the repository root. The
defaults build the 60 s version: the WAV header of every candidate clip is read
first so that only clips that can pass the cap are fetched (about 1.5 GB), and
the audio bytes are stored unchanged.

```bash
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir>
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir> --push
```

The full version is 41.1 GB of source audio, almost all of it 16 bit PCM WAV.
It is stored as FLAC, which brings it to 20.4 GB without changing a sample:
each FLAC file is decoded again and compared sample for sample with the decoded
source before upload, and a clip that fails the comparison would keep its
source bytes (none did). Sampling rate, bit depth and channel layout are
unchanged. The 44 MP3 clips keep their source bytes. `--shard-bytes` makes the
build fetch, verify, write, upload and delete one shard of clips at a time, so
it needs about 2 GB of local disk, and a rerun resumes after the last uploaded
shard. `ffmpeg` must be on the path.

```bash
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir> --max-duration=none --audio-format=flac --shard-bytes=500000000 --workers=2 --repo-id=<user>/MMAU-Pro-AT2T-Reranking-Full --push --public
```

The log directory receives `rows.csv` (one row per source item with the
decision, the reason, the decoded audio properties and the stored format and
size), `summary.json` (counts, duration buckets, parameters, timings, pushed
revision) and the rendered dataset card. The candidate list of each query is
ordered by a hash of the query and document ids, so list position carries no
label signal.

## Quality checks

`quality_checks.py` reads the pinned Hub revision without decoding audio. It
reports whether a question contains its answer text, how often question
wordings and five-word prefixes repeat, writes a fixed sample of 30 questions
for manual reading, and measures a text-only shortcut by ranking the options
against the question text alone with a small text embedding model.

```bash
python -m scripts.data.mmau_pro.quality_checks --log-dir=<log dir> --task=MMAUProMiniAT2TReranking
python -m scripts.data.mmau_pro.quality_checks --log-dir=<log dir> --task=MMAUProAT2TReranking --text-model=none
```

`--text-model=none` runs only the static checks.

| Static check | 60 s version | Full version |
|---|---|---|
| Queries | 1,488 | 3,116 |
| Question contains the answer text | 4 | 6 |
| Question contains a distractor text | 8 | 10 |
| Longest option is the answer | 0.296 | 0.346 |
| Gold position in the candidate list (0, 1, 2, 3) | 387, 368, 346, 387 | 818, 758, 762, 778 |
| Distinct question wordings | 1,277 | 2,627 |

The longest option is the answer for 0.297 of the clips of at most 60 s, 0.381
of the clips between 60 s and 3 min and 0.399 of the clips over 3 min. The
questions about long clips therefore give away more through the option texts
than the questions about short clips. The question-only rows of the baseline
table below show the same thing with a model.

## Baselines

`controls.py` scores a model through `mteb.evaluate` on the task as shipped
(`matched`), with the audio column removed (`question-only`), or with every
question paired with the clip of another question that has different audio
(`shuffled-audio`). It also reports accuracy by clip duration bucket and by
category, and records how much of a clip the model wrapper encodes.

```bash
python -m scripts.data.mmau_pro.controls --model=jinaai/jina-embeddings-v5-omni-nano --task=MMAUProAT2TReranking --control=shuffled-audio --log-dir=<log dir>
python -m scripts.data.mmau_pro.controls --model=jinaai/jina-embeddings-v5-omni-nano --task=MMAUProMiniAT2TReranking --control=shuffled-audio --log-dir=<log dir>
```

Chance is 0.25 for both tasks.

### `MMAUProMiniAT2TReranking` (1,488 queries, clips of at most 60 s)

| Run | Accuracy |
|---|---|
| `mteb/baseline-random-encoder` | 0.237 |
| `intfloat/multilingual-e5-small`, question only | 0.270 |
| longest option heuristic, no model | 0.296 |
| `laion/clap-htsat-fused`, question only | 0.264 |
| `laion/clap-htsat-fused`, matched | 0.300 |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | 0.288 |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 0.230 |
| `jinaai/jina-embeddings-v5-omni-nano`, matched | 0.378 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched | 0.493 |

The omni model is 12.8 points above chance with the matched clip and falls to
chance or below when the clip is shuffled or removed, so its score comes from
the audio. CLAP stays close to the longest option heuristic. The larger LCO
omni model reaches 0.493, so the task separates models by capacity and is far
from solved.

### `MMAUProAT2TReranking` (3,116 queries, no duration cap)

The audio window is what the MTEB wrapper of each model passes on from one
clip. `jina-embeddings-v5-omni-nano` gets the first 30 s, `LCO-Embedding-Omni-3B`
the first 300 s. `clap-htsat-fused` gets the whole clip through its fusion
input, which is one 10 s window holding the whole clip shrunk in time plus
three 10 s crops.

| Run | Audio window | All (3,116) | At most 60 s (1,492) | 60 s to 3 min (628) | Over 3 min (996) |
|---|---|---|---|---|---|
| `mteb/baseline-random-encoder` | none | 0.236 | 0.235 | 0.237 | 0.237 |
| longest option heuristic, no model | none | 0.346 | 0.297 | 0.381 | 0.399 |
| `laion/clap-htsat-fused`, question only | none | 0.283 | 0.263 | 0.283 | 0.313 |
| `laion/clap-htsat-fused`, matched | whole clip, fused | 0.308 | 0.299 | 0.274 | 0.343 |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | none | 0.327 | 0.285 | 0.334 | 0.386 |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 30 s | 0.261 | 0.253 | 0.263 | 0.273 |
| `jinaai/jina-embeddings-v5-omni-nano`, matched | 30 s | 0.382 | 0.375 | 0.347 | 0.415 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, question only | none | 0.359 | 0.301 | 0.387 | 0.430 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched | 300 s | 0.515 | 0.489 | 0.503 | 0.562 |

Reading the table.

- The first bucket reproduces the 60 s task for every model (0.299, 0.375 and
  0.489 against 0.300, 0.378 and 0.493).
- The questions about long clips are easier to guess from the text. Question
  only accuracy rises from 0.29 to 0.39 for the jina model and from 0.30 to
  0.43 for the LCO model between the first and the last bucket, and the longest
  option heuristic rises from 0.30 to 0.40. Scores in the long buckets have to
  be compared with the question only row, not with 0.25.
- A model with a 30 s window gains little from long clips. The jina model is
  9.0 points above its question only score on clips of at most 60 s, 1.3 points
  on clips between 60 s and 3 min and 2.9 points on clips over 3 min.
- A model with a 300 s window keeps most of its gain. The LCO model is 18.8,
  11.6 and 13.2 points above its question only score in the three buckets.
  377 of the 996 clips over 3 min (38 percent) are longer than its window.
- Shuffling the clips puts the jina model at chance in every bucket, below its
  question only score, so a wrong clip misleads the model and the matched
  score depends on the right clip.

Accuracy by category for the matched runs on the full version.

| Category | Queries | CLAP | jina nano | LCO 3B |
|---|---|---|---|---|
| music | 1,340 | 0.310 | 0.465 | 0.560 |
| speech | 817 | 0.250 | 0.327 | 0.519 |
| sound | 785 | 0.371 | 0.322 | 0.462 |
| sound_speech | 85 | 0.235 | 0.271 | 0.388 |
| sound_music | 44 | 0.432 | 0.295 | 0.477 |
| music_speech | 38 | 0.289 | 0.263 | 0.368 |
| sound_music_speech | 7 | 0.000 | 0.286 | 0.143 |

All runs on the full version went through `mteb.evaluate` on one L4 GPU. The
CLAP and LCO matched runs were scored in three contiguous blocks of queries
(`--shard=0/3`, `1/3`, `2/3`) and the counts were added up, which is exact for
a per-query metric. LCO ran with batch size 1 and the other models with batch
size 4.
