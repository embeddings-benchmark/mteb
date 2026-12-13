# MMAU-Pro in MTEB

Two tasks give a multiple-choice reranking view of
[MMAU-Pro](https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro)
([paper](https://arxiv.org/abs/2508.13992), CC BY-NC 4.0). A query is one audio
clip plus a written English question. In the `voice_chat` items the real
question is spoken inside the clip and the written question is a generic
instruction from the source. In the `spatial_audio` items the question asks
where a sound or speaker is, a cue that MTEB loses when it mixes stereo clips
down to mono (see "Spatial items" below). The candidates are the answer options of
that item as the source gives them, and exactly one is correct. The main score
is accuracy at rank one. Most items have four options and some have between 2
and 11, so chance differs per query. The expected chance accuracy is the mean
of one over the number of options.

| Task | Hub dataset | Clips | Queries | Audio | Expected chance |
|---|---|---|---|---|---|
| `MMAUProAT2TReranking` | `omkar334/MMAU-Pro-AT2T-Reranking-Full` | 1.5 s to 10 min | 4,133 | 138.6 hours, 21.6 GB | 0.258 |
| `MMAUProMiniAT2TReranking` | `omkar334/MMAU-Pro-AT2T-Reranking` | at most 60 s | 2,402 | 17.3 hours, 2.9 GB | 0.264 |

`MMAUProAT2TReranking` is the full version. `MMAUProMiniAT2TReranking` is the
60 s version, a subset of it. The two tasks share every selection rule except
the duration cap. The 2,402 queries of the mini task are all part of the full
one, with the same ids, questions, options and decoded audio samples.

## Selection rule

The source has 5,305 items. An item is kept when all of the following hold.

1. Its category is `sound`, `music`, `speech`, `sound_speech`, `sound_music`,
   `music_speech`, `sound_music_speech`, `voice_chat` or `spatial_audio`.
2. It references exactly one audio file.
3. After empty option strings are removed it has at least two options, with no
   duplicates after Unicode and case normalisation. All options are kept, so
   the number of candidates per query is the number of options in the source.
4. The answer string equals exactly one option. If it does not, it is matched
   again after Unicode (NFKC), case and whitespace normalisation of both sides,
   and the item is kept only when exactly one option matches. In
   `spatial_audio` items every option is then put in sentence case (first
   letter upper case), because the source capitalises only the answer.
5. The clip decodes completely and is not silent. No clip failed this rule.
6. Only for `MMAUProMiniAT2TReranking`: the clip is at most 60 seconds long.

Rules 1 to 5 keep 4,133 items, which is the full version. Rule 6 keeps 2,402 of
them.

| Category | Source items | Full | At most 60 s |
|---|---|---|---|
| music | 1,418 | 1,418 | 412 |
| sound | 1,048 | 1,027 | 581 |
| speech | 891 | 891 | 658 |
| sound_speech | 88 | 88 | 81 |
| sound_music | 50 | 46 | 45 |
| music_speech | 46 | 46 | 21 |
| sound_music_speech | 7 | 7 | 7 |
| voice_chat | 290 | 289 | 276 |
| open | 625 | 0 | 0 |
| multi | 430 | 0 | 0 |
| spatial_audio | 325 | 321 | 321 |
| instruction following | 87 | 0 | 0 |
| Total | 5,305 | 4,133 | 2,402 |

| Reason for dropping | Items | Applies to |
|---|---|---|
| open-ended item without distractors (`open`) | 625 | both |
| multi-audio item (`multi`) | 430 | both |
| no answer options (`instruction following`) | 87 | both |
| answer is not exactly one of the options | 29 | both |
| fewer than 2 options | 1 | both |
| longer than 60 s | 1,731 | 60 s version only |

| Options per query | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|
| Full | 128 | 225 | 3,625 | 49 | 15 | 10 | 19 | 1 | 53 | 8 |
| At most 60 s | 113 | 214 | 1,984 | 12 | 5 | 6 | 19 | 1 | 46 | 2 |

The `metadata` config of both Hub datasets has one row per query with
`category`, `duration_seconds`, `duration_bucket`, `num_options`,
`trend_template`, `spoken_question`, `spatial` and `repair`, so scores can be
broken down by any of them. `spoken_question` is true exactly for the
`voice_chat` items, and `spatial` exactly for the `spatial_audio` items.

### Spoken question items (`voice_chat`)

The 290 `voice_chat` items have one clip each, four options and an answer
that is one of them. The question and the options are read out in the clip,
and the written `question` field holds one of 127 generic instructions
such as "Choose the correct option that answers the question in the audio
from the options given below." The query text is that field, unchanged. The
written question therefore carries no information about the item, and the
options (numbers, dates, names, short phrases) are the only text a model can
match without the audio. 289 are kept. `bb64943d` stays out because its
answer ("Pmatches with  3; ...") matches none of its options. 196 of the kept
clips are 44.1 kHz PCM WAV and are stored as FLAC. 93 are MP3 streams at
24 kHz inside files named `.wav` in the source; they keep their source bytes
and their `.wav` name, and decode through the `datasets` audio feature like
the other clips. 276 are at most 60 s long and are also in the 60 s version.

### Repairs and items whose answer matches no option

Ten items are kept after a logged repair.

| Source id | Category | Repair |
|---|---|---|
| `7cabb616` | sound | the matching option has trailing whitespace |
| `4caf6347` | sound_music | answer "It is expandable", option "it is expandable" |
| `385413ad` | sound_music | answer "A thousand years", option "a thousand years" |
| `d24b98c4` | speech | one of three options is an empty string and is removed, two remain |
| `ba0999bf`, `be5f83f1` | spatial_audio | answer "To the right " has a trailing space |
| `9984678a`, `cbe770b0` | spatial_audio | answer "to the left " has a trailing space |
| `5f0f6595`, `3ae5b247` | spatial_audio | answer "left, behind", option "Left, Behind" |

29 items stay out because no option equals the answer after normalisation.
Choosing a gold option for them would be a guess.

| Source id | Options | Answer | Closest option or reason |
|---|---|---|---|
| `c2745e28`, `102fa0d5` | 4 | It occurs in the beginning | It occurs only once in the beginning |
| `787d01dd` | 4 | After 1 sound | After 1 seconds |
| `26f8e43b` | 5 | After 2 seconds | After 2 sounds |
| `3ddef62f`, `6f9e01d5`, `07586ba3`, `d394ba91` | 4 | None of these two sounds | sounds heard None of these two sounds |
| `f34a9281` | 4 | neutralisation reaction | neutralization reaction |
| `c4cff4ff` | 4 | none of the given options | none of the options |
| `3a00de9b` | 4 | names a kick drum | the option names a drum |
| `077db568` | 6 | lists four of the options at once | more than one option is correct |
| `309ce16d`, `5bff31a6`, `16cdc92f`, `3cca0620`, `f2bc78b9`, `8fedc6db`, `b687a8d2` | 10 | Rectangle, Oil, Spatula, Thick batter, Diamond painting, Circle, Katydid | the answer is not among the ten options |
| `79dc9460`, `64e1fb34`, `1b052424`, `545e70cf`, `067fd85f` | 10 | Increase or Decrease | the answer is not among the ten options |
| `42a0f5c2`, `b70061f5`, `adc541a4`, `3ac5e0ca` (`spatial_audio`) | 2 to 4 | spans several options, e.g. "Jack, software engineer" | the options are "Jack" and "software engineer" |
| `bb64943d` (`voice_chat`) | 4 | Pmatches with 3; Q matches with 4; R matches with 5; S matches with 2 | P matches with 3; Q matches with 4; R matches with 5; S matches with 2 (a missing space) |

No item of a kept category has duplicate options, and the empty string in `d24b98c4`
is the only placeholder option.

### Templated trend items

194 `sound` items, all with clips of at most 60 s, share the option set
Increase, Decrease, Remain constant, Not enough information (180 with exactly
these four options and 14 with ten options that include them). In all of them
a question of the form "What trend can be observed ..." has the answer Increase
and a question of the form "If the audio is reversed ..." has the answer
Decrease, so the question wording alone gives the answer. They are kept to
stay close to the source benchmark and are marked with `trend_template` in the
`metadata` config. The baseline tables below report every score with and
without them. On an earlier build with only four-option items, a small text
embedding model that never hears the audio (`intfloat/multilingual-e5-small`)
scored 0.32 with these items and 0.27 without them.

## What the full version covers

"Full" means every source item that can be scored as a choice among its own
options from one clip and a written question. Nothing is dropped for length,
size, cost or number of options. The 1,172 items that are still excluded fall
into two groups.

- 1,142 items in three source categories that cannot be scored as a choice
  among options from one clip. `open` (625) has a single reference answer and
  no distractors (624 items have zero or one option), `instruction following`
  (87) has no options and no answer, and `multi` (430) asks about two or three
  separate clips per question ("Which of the audios ..."). An MTEB query holds
  one clip, and joining the clips into one would make up a structure the
  source does not have.
- 30 items in the kept categories without a usable gold label. 29 have an
  answer that matches no option (table above) and one has a single option.

The duration cap of the 60 s version keeps the `short` bucket and the lower
part of the `medium` bucket of the source (median kept clip 21 s).

### Spatial items

The 325 `spatial_audio` items have one clip each and 2 to 8 options. 321 are
kept: 4 have an answer that spans several options, such as "Jack, software
engineer" for the options "Jack" and "software engineer", and 6 needed the
whitespace or case repair. All 321 clips are stereo and at most 60 s long, so
they are in both tasks and flagged `spatial` in `metadata`. Two caveats.

- Their questions ask where a sound or speaker is ("the person on the left",
  "rotating clockwise", "front" or "behind"). `AudioCollator.resample_audio`
  in `mteb/models/modality_collators.py` averages the channels of every clip
  before a model sees it, so the cue the question asks about is lost as MTEB
  evaluates today. The items are kept so that the task covers the whole
  source and can be scored with stereo input later. Filter on `spatial` to
  leave them out of a breakdown.
- In the source the options give the answer away. In 310 of the 325 items the
  answer is the first option, and in 210 it is the only option that starts
  with a capital letter ("The person on the left", "the person on the
  right", "the person in the center"). The candidate order is shuffled by a
  hash, and every option of a spatial item is put in sentence case, so after
  the build no kept spatial item has a single capitalised option. Nothing
  else in the option text is changed. Among the other kept items the answer
  is the only capitalised option in 13 of 3,812, which is left as in the
  source.

One `open` item, `d50bc715`, is a spatial question with three options of the
same kind and stays out with the rest of `open`. The longer
buckets run from 3 to 10 minutes, where most embedding models truncate.

## Duration distribution of the full version

| Clip duration | Queries | Hours of audio | Stored GB |
|---|---|---|---|
| at most 60 s | 2,406 | 17.4 | 1.5 |
| 60 s to 3 min | 666 | 22.0 | 2.1 |
| over 3 min | 1,061 | 99.2 | 18.0 |
| Total | 4,133 | 138.6 | 21.6 |

| Category | at most 60 s | 60 s to 3 min | over 3 min |
|---|---|---|---|
| music | 412 | 431 | 575 |
| sound | 581 | 77 | 369 |
| speech | 662 | 135 | 94 |
| sound_speech | 81 | 2 | 5 |
| sound_music | 45 | 0 | 1 |
| music_speech | 21 | 8 | 17 |
| sound_music_speech | 7 | 0 | 0 |
| voice_chat | 276 | 13 | 0 |
| spatial_audio | 321 | 0 | 0 |

Clip length is 1.5 s at the shortest, 52 s at the median, 121 s on average and
600 s at the longest. The first bucket holds 2,406 queries and the 60 s version
2,402, because four clips are a fraction of a millisecond longer than 60 s and
round to 60.000 s in the metadata. 3,222 clips are sampled at 16 kHz, 582 at
48 kHz, 236 at 44.1 kHz and 93 at 24 kHz. 757 are stereo. 1,037 queries share their audio
bytes with at least one other query, because the source asks several questions
about some clips.

## Build

The source archive `data.zip` is 47.5 GB. `create_data.py` never downloads it
whole. It reads the zip central directory with HTTP range requests and fetches
single members. Every fetched clip is CRC checked and fully decoded.

Install the audio and development dependencies with
`uv sync --extra audio --group dev`, then run from the repository root. The
defaults build the 60 s version: the WAV header of every candidate clip is read
first so that only clips that can pass the cap are fetched (about 1.7 GB), and
the audio bytes are stored unchanged.

```bash
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir>
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir> --push
```

The full version is 42.4 GB of source audio, almost all of it 16 bit PCM WAV.
It is stored as FLAC, which brings it to 21.2 GB without changing a sample:
each FLAC file is decoded again and compared sample for sample with the decoded
source before upload, and a clip that fails the comparison would keep its
source bytes (none did). Sampling rate, bit depth and channel layout are
unchanged. The 46 MP3 clips and the 93 MP3 streams of `voice_chat` keep their
source bytes. `--shard-bytes` makes the build fetch, verify, write, upload and
delete one shard of clips at a time, so it needs about 2 GB of local disk, and
a rerun resumes after the last uploaded shard. Without `--push` the shards are
written to `<work dir>/local_queries` and kept, nothing is uploaded, and a
later run with the same arguments plus `--push` uploads those files without
fetching their clips again. `ffmpeg` must be on the path.

```bash
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir> --max-duration=none --audio-format=flac --shard-bytes=500000000 --workers=2 --repo-id=<user>/MMAU-Pro-AT2T-Reranking-Full --push --public
```

`--base-log-dir` points at the log directory of an earlier build. Items kept
by that build are taken over from its `rows.csv` without being fetched again,
and only the other kept items are fetched and uploaded, as extra
`queries/<prefix>-*.parquet` shards next to the existing ones. The prefix is
`test-added` unless `--shard-prefix` sets another one, and the script refuses
to overwrite a shard that is already on the Hub. Both Hub datasets were
extended this way twice: once when the option limit was removed
(`test-added`) and once when `voice_chat` and `spatial_audio` were added
(`test-added-v3`), so
every query of the earlier revisions is unchanged in the current ones.

```bash
python -m scripts.data.mmau_pro.create_data --work-dir=<work dir> --log-dir=<log dir> --max-duration=none --audio-format=flac --shard-bytes=500000000 --workers=2 --repo-id=<user>/MMAU-Pro-AT2T-Reranking-Full --base-log-dir=<earlier log dir> --shard-prefix=test-added-v3 --push --public
```

The log directory receives `rows.csv` (one row per source item with the
decision, the reason, the kept options, the trend, spoken question and spatial
flags, any repair, the
decoded audio properties and the stored format and size), `summary.json` (counts, duration buckets, parameters, timings, pushed
revision) and the rendered dataset card. The candidate list of each query is
ordered by a hash of the query and document ids, so list position carries no
label signal.

## Quality checks

`quality_checks.py` reads the pinned Hub revision without decoding audio. It
reports the number of options per query and the expected chance accuracy,
whether a question contains its answer text, how often question wordings and
five-word prefixes repeat, how well the wording rule answers the trend items,
writes a fixed sample of 30 questions for manual reading, and can measure a
text-only shortcut by ranking the options against the question text alone with
a small text embedding model.

```bash
python -m scripts.data.mmau_pro.quality_checks --log-dir=<log dir> --task=MMAUProMiniAT2TReranking --text-model=none
python -m scripts.data.mmau_pro.quality_checks --log-dir=<log dir> --task=MMAUProAT2TReranking --text-model=none
```

`--text-model=none` runs only the static checks.

The table below and the baselines that follow were measured on the previous
revisions, without the `voice_chat` and `spatial_audio` items (1,805 and
3,523 queries). Those queries are unchanged in the current revisions, so every
number holds for them. The 597 and 610 added queries were scored separately
with `--tail=610` (see "Current revisions" under Baselines).

| Static check | 60 s version | Full version |
|---|---|---|
| Queries | 1,805 | 3,523 |
| Expected chance accuracy | 0.253 | 0.251 |
| Expected chance accuracy without trend items | 0.254 | 0.252 |
| Trend items answered by the wording rule | 194 of 194 | 194 of 194 |
| Question contains the answer text | 19 | 21 |
| Question contains a distractor text | 18 | 20 |
| Longest option is the answer | 0.264 | 0.324 |
| Longest option is the answer, without trend items | 0.295 | 0.343 |
| Gold position in the candidate list (0, 1, 2, 3, later) | 472, 449, 412, 436, 36 | 924, 864, 838, 839, 58 |
| Distinct question wordings | 1,435 | 2,856 |

The longest option is the answer for 0.265 of the clips of at most 60 s (0.297
without trend items), 0.378 of the clips between 60 s and 3 min and 0.391 of
the clips over 3 min. The questions about long clips therefore give away more
through the option texts than the questions about short clips. The
question-only rows of the baseline table below show the same thing with a
model.

## Baselines

`controls.py` scores a model through `mteb.evaluate` on the task as shipped
(`matched`), with the audio column removed (`question-only`), or with every
question paired with the clip of another question that has different audio
(`shuffled-audio`). It reports accuracy by clip duration bucket, by category,
by number of options and with and without the trend items, and records how
much of a clip the model wrapper encodes. `--tail=N` scores only the last N
queries of the dataset.

```bash
python -m scripts.data.mmau_pro.controls --model=jinaai/jina-embeddings-v5-omni-nano --task=MMAUProAT2TReranking --control=shuffled-audio --log-dir=<log dir>
python -m scripts.data.mmau_pro.controls --model=jinaai/jina-embeddings-v5-omni-nano --task=MMAUProMiniAT2TReranking --control=shuffled-audio --log-dir=<log dir>
```

All model runs went through `mteb.evaluate` on one L4 GPU. LCO ran with batch
size 1 and the other models with batch size 4.

### Current revisions (with `voice_chat` and `spatial_audio`)

Each row adds the counts of the run on the earlier queries (tables below) and
of one run on the 610 added queries of the full version (`--tail=610`). The
597 added queries of the 60 s version are the subset of those 610 with clips of
at most 60 s, scored by the same run (same ids, options and decoded audio). The
added queries have no trend items, so they count in both columns. Chance is
0.258 for the full version and 0.264 for the 60 s version (0.259 and 0.267
without trend items).

#### `MMAUProAT2TReranking`

| Run | All (4,133) | Without trend items (3,939) | voice_chat (289) | spatial_audio (321) |
|---|---|---|---|---|
| expected chance | | | 0.250 | 0.344 |
| `mteb/baseline-random-encoder` | 0.247 | 0.248 | 0.242 | 0.374 |
| `laion/clap-htsat-fused`, question only | 0.285 | 0.285 | 0.208 | 0.380 |
| `laion/clap-htsat-fused`, matched | 0.290 | 0.300 | 0.197 | 0.333 |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | 0.338 | 0.324 | 0.277 | 0.358 |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 0.280 | 0.273 | 0.318 | 0.352 |
| `jinaai/jina-embeddings-v5-omni-nano`, matched | 0.373 | 0.369 | 0.242 | 0.368 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, question only | 0.358 | 0.358 | 0.332 | 0.396 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched | 0.521 | 0.501 | 0.446 | 0.449 |

#### `MMAUProMiniAT2TReranking`

| Run | All (2,402) | Without trend items (2,208) | voice_chat (276) | spatial_audio (321) |
|---|---|---|---|---|
| expected chance | | | 0.250 | 0.344 |
| `mteb/baseline-random-encoder` | 0.255 | 0.259 | 0.250 | 0.374 |
| `laion/clap-htsat-fused`, question only | 0.276 | 0.276 | 0.210 | 0.380 |
| `laion/clap-htsat-fused`, matched | 0.278 | 0.294 | 0.199 | 0.333 |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | 0.323 | 0.298 | 0.272 | 0.358 |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 0.291 | 0.283 | 0.312 | 0.352 |
| `jinaai/jina-embeddings-v5-omni-nano`, matched | 0.368 | 0.359 | 0.235 | 0.368 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, question only | 0.327 | 0.325 | 0.333 | 0.396 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched | 0.516 | 0.480 | 0.457 | 0.449 |

- `voice_chat`: only LCO is well above chance (0.446, against 0.332 question
  only). The jina and CLAP models are at or below chance, and
  their question only runs are as good or better, because the written question
  is a generic instruction and the options are the only text to match.
- `spatial_audio`: chance is 0.344 (mostly three options). After the sentence
  case fix, question only runs are 0.36 to 0.40, so some questions carry
  content cues ("which speaker is most likely to spend time with teenagers").
  LCO matched reaches 0.449, 5 points above its question only score, although
  the clips are mixed down to mono.

### `MMAUProMiniAT2TReranking` (1,805 queries, clips of at most 60 s)

Every row is one run on the whole task at the pinned revision.

| Run | All (1,805) | Without trend items (1,611) | Trend items only (194) |
|---|---|---|---|
| expected chance | 0.253 | 0.254 | 0.239 |
| `mteb/baseline-random-encoder` | 0.235 | 0.237 | 0.216 |
| longest option heuristic, no model | 0.264 | 0.295 | 0.000 |
| `laion/clap-htsat-fused`, question only | 0.268 | 0.267 | 0.273 |
| `laion/clap-htsat-fused`, matched | 0.280 | 0.302 | 0.093 |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | 0.325 | 0.291 | 0.603 |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 0.277 | 0.265 | 0.371 |
| `jinaai/jina-embeddings-v5-omni-nano`, matched | 0.388 | 0.379 | 0.469 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, question only | 0.314 | 0.309 | 0.356 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched | 0.537 | 0.491 | 0.917 |

Without the trend items the picture is the one of the earlier four-option
build: the jina model is 8.8 points above its question-only score with the
matched clip and falls below it when the clip is shuffled, CLAP stays close to
the longest option heuristic, and the LCO model reaches 0.49. The trend items
move the scores of single models by up to 5 points in either direction. The
jina model answers 0.60 of them from the question alone, the LCO model answers
0.92 of them with the clip and 0.36 without it, and CLAP falls to 0.09 on
them. The column without trend items is the one to use when comparing models.

### `MMAUProAT2TReranking` (3,523 queries, no duration cap)

The audio window is what the MTEB wrapper of each model passes on from one
clip. `jina-embeddings-v5-omni-nano` gets the first 30 s, `LCO-Embedding-Omni-3B`
the first 300 s. `clap-htsat-fused` gets the whole clip through its fusion
input, which is one 10 s window holding the whole clip shrunk in time plus
three 10 s crops.

| Run | Audio window | All (3,523) | Without trend items (3,329) | At most 60 s (1,809) | 60 s to 3 min (653) | Over 3 min (1,061) |
|---|---|---|---|---|---|---|
| expected chance | none | 0.251 | 0.252 | 0.253 | 0.250 | 0.249 |
| `mteb/baseline-random-encoder` | none | 0.235 | 0.236 | 0.235 | 0.237 | 0.235 |
| longest option heuristic, no model | none | 0.324 | 0.343 | 0.265 | 0.378 | 0.391 |
| `laion/clap-htsat-fused`, question only | none | 0.282 | 0.283 | 0.267 | 0.279 | 0.311 |
| `laion/clap-htsat-fused`, matched | whole clip, fused | 0.293 | 0.305 | 0.279 | 0.268 | 0.334 |
| `jinaai/jina-embeddings-v5-omni-nano`, question only | none | 0.341 | 0.325 | 0.324 | 0.329 | 0.376 |
| `jinaai/jina-embeddings-v5-omni-nano`, shuffled audio | 30 s | 0.270 | 0.261 | 0.277 | 0.257 | 0.267 |
| `jinaai/jina-embeddings-v5-omni-nano`, matched | 30 s | 0.385 | 0.380 | 0.389 | 0.340 | 0.405 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, question only | none | 0.357 | 0.357 | 0.313 | 0.378 | 0.418 |
| `LCO-Embedding/LCO-Embedding-Omni-3B`, matched | 300 s | 0.534 | 0.511 | 0.535 | 0.498 | 0.553 |

All trend items are in the first bucket. Without them that bucket has 1,615
queries and the scores are 0.237 (random), 0.266 and 0.302 (CLAP question only
and matched), 0.290, 0.259 and 0.379 (jina question only, shuffled and
matched), 0.308 and 0.489 (LCO question only and matched).

Every model row of this table is the sum of two runs: an earlier run on the
3,116 queries of the previous revision, which are unchanged, and a run on the
407 queries added since (`--tail=407`). Accuracy is a per-query count, so
adding the counts gives the score of one run on all 3,523 queries. In the
earlier runs CLAP and LCO matched were scored in three contiguous blocks of
queries. In the shuffled audio row the 407 added questions were shuffled among
themselves. The whole task was not run in one piece at the current revision.

Reading the table.

- The first bucket reproduces the 60 s task for every model.
- The questions about long clips are easier to guess from the text. Question
  only accuracy rises from 0.29 (without trend items) to 0.38 for the jina
  model and from 0.31 to 0.42 for the LCO model between the first and the last
  bucket, and the longest option heuristic rises from 0.30 to 0.39. Scores in
  the long buckets have to be compared with the question only row, not with
  chance.
- A model with a 30 s window gains little from long clips. Without trend items
  the jina model is 8.9 points above its question only score on clips of at
  most 60 s, 1.1 points on clips between 60 s and 3 min and 2.9 points on clips
  over 3 min.
- A model with a 300 s window keeps most of its gain. The LCO model is 18.1,
  12.0 and 13.5 points above its question only score in the three buckets.
  413 of the 1,061 clips over 3 min (39 percent) are longer than its window.
- Shuffling the clips puts the jina model near chance in every bucket, below
  its question only score, so a wrong clip misleads the model and the matched
  score depends on the right clip.

Accuracy by category for the matched runs on the full version.

| Category | Queries | CLAP | jina nano | LCO 3B |
|---|---|---|---|---|
| music | 1,418 | 0.303 | 0.454 | 0.554 |
| sound | 1,027 | 0.310 | 0.342 | 0.542 |
| speech | 891 | 0.262 | 0.346 | 0.524 |
| sound_speech | 88 | 0.239 | 0.273 | 0.375 |
| sound_music | 46 | 0.435 | 0.283 | 0.457 |
| music_speech | 46 | 0.283 | 0.283 | 0.348 |
| sound_music_speech | 7 | 0.000 | 0.286 | 0.143 |
| voice_chat | 289 | 0.197 | 0.242 | 0.446 |
| spatial_audio | 321 | 0.333 | 0.368 | 0.449 |
