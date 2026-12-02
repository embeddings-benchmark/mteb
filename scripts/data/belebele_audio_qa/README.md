# 2M-Belebele listening comprehension

`BelebeleAT2TReranking` is one multilingual task with English (`eng_Latn`) and
Swahili (`swh_Latn`) test subsets. The query contains a human-read passage and
the original written question. MTEB ranks that question's four original text
answers in the source option order with one positive qrel. The main score is
top-1 accuracy, with 25% chance for uniform guessing.

The converter reads the passage audio and QA columns of the selected language's
pinned Parquet using HTTP range requests. The first released human take of
each sentence is resampled to 16 kHz where needed and concatenated in source
sentence order. Speakers can change between sentences. Questions about the same
passage use the same local WAV. The passage transcript and source metadata are
used during conversion and never added as encoder input. Spoken questions and
answers are outside the projected columns. On a cold build, the projected
compressed columns are about 3.37 GB for English or 5.36 GB for Swahili.
Parquet stores alternate passage takes in the same column. The cache keeps
only the selected takes.

## Source and attribution

The adaptation uses Meta's [2M-Belebele release at
`1355a3bf763d9b3d3862ad0ce7d157819576fbf4`](https://huggingface.co/datasets/facebook/2M-Belebele/tree/1355a3bf763d9b3d3862ad0ce7d157819576fbf4)
and follows its [CC BY-SA 4.0 terms](https://creativecommons.org/licenses/by-sa/4.0/).
The authors describe the source in their [Findings of ACL 2025
paper](https://aclanthology.org/2025.findings-acl.569/).
The audio includes records from [FLEURS](https://huggingface.co/datasets/google/fleurs)
(Conneau et al., [2022](https://arxiv.org/abs/2205.12446),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and new Meta
recordings. The text comes from FLORES-200 and Belebele, both CC BY-SA 4.0.
Each converted subset includes an attribution notice and its source audit.

## Build and evaluate

Run from the repository root. Install the audio extra for decoding and the
image extra for the built-in random encoder's shared media dependencies.
Follow the [MTEB audio installation notes](https://embeddings-benchmark.github.io/mteb/installation/)
for compatible FFmpeg libraries when using TorchCodec.

```bash
uv sync --extra audio --extra image
export MTEB_BELEBELE_AUDIO_DATA=/path/to/belebele-data

uv run --no-sync python -m scripts.data.belebele_audio_qa.create_data \
  --language eng_Latn swh_Latn

uv run --no-sync mteb run -m mteb/baseline-random-encoder -t BelebeleAT2TReranking

uv run --no-sync python -m scripts.data.belebele_audio_qa.evaluate \
  --model mteb/baseline-random-encoder --output /tmp/belebele-random.json

uv run --no-sync python -m scripts.data.belebele_audio_qa.evaluate \
  --model VoiceNet/voiceclap-small --device mps --output /tmp/belebele-voiceclap.json

uv run --no-sync python -c 'import mteb; mteb.get_task("BelebeleAT2TReranking").calculate_descriptive_statistics(overwrite_results=True, num_proc=2)'

uv run --no-sync pytest tests/test_tasks/test_belebele_audio_qa.py \
  tests/test_tasks/test_task_quality.py tests/test_evaluators/test_RetrievalEvaluator.py \
  tests/test_evaluators/test_retrieval_metrics.py
```

Pass one language to `--language` to build or score a single subset. The default
cache is `~/.cache/mteb/datasets/2M-Belebele/<source-revision>`. Setting
`MTEB_CACHE` changes the base cache directory. The normal task entry point prepares a missing subset on
first use. After conversion, `HF_HUB_OFFLINE=1` can be used with locally cached
model weights. Use `--device cpu` or `--device cuda` on other machines. The
registered VoiceCLAP-Small loader uses custom model code from the pinned
checkpoint. Transformers can display a trust prompt while loading it.

The embedding run keeps the model, questions, candidates, qrels and scorer
fixed. Question-only removes the audio input. Shuffled uses a seeded
within-language derangement of unique passage recordings, so every question
receives a different recording and questions sharing a passage remain grouped.
VoiceCLAP-Small is an English voice-caption model. Its registered MTEB wrapper
uses the first 30 seconds. The script records the number of truncated queries
and passages in each condition.

## Reproduce the Whisper and E5 baseline

This baseline was tested on Apple Silicon with Python 3.11. After building the
dataset above, select Python 3.11 for the MTEB environment and install the
optional MLX dependencies in a separate directory.

```bash
uv sync --python 3.11 --extra audio --extra image
whisper_deps="$(mktemp -d)"
uv pip install --target "$whisper_deps" --python .venv/bin/python \
  mlx==0.32.5 tiktoken==0.14.0 more-itertools==11.2.1 numba==0.68.1 numpy==2.4.6
uv pip install --no-deps --target "$whisper_deps" --python .venv/bin/python \
  mlx-whisper==0.4.3

PYTHONPATH="$whisper_deps" uv run --no-sync python \
  -m scripts.data.belebele_audio_qa.evaluate_whisper_e5 \
  --output-dir /tmp/belebele-whisper-e5
```

The runner loads [Whisper large-v3-turbo](https://huggingface.co/mlx-community/whisper-large-v3-turbo/tree/a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb)
and [multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
at the tested revisions. Whisper transcribes each full WAV once in the subset's
language. E5 embeds the written question followed by the generated transcript
with its `query:` prefix and embeds each original answer with its `passage:`
prefix. Question-only omits the transcript. Shuffled uses the same seeded
passage derangement as the VoiceCLAP run (seed 2026).

Reuse the output directory to resume transcription. The runner saves the model
and dataset revisions, audio coverage, token truncation counts, and scores in
`full.json`, with MTEB predictions under `full/<condition>/`. Add
`--passages-per-language 2` for a smoke test that saves its results under
`pilot/` and in `pilot.json`.

| Top-1 accuracy | English | Swahili |
| --- | ---: | ---: |
| Chance | 25.00% | 25.00% |
| Matched audio | 32.74% | 26.17% |
| Question only | 29.18% | 24.94% |
| Shuffled audio | 27.28% | 23.39% |

The full run used 488 recordings and 898 questions per language. Whisper
received the complete recordings and no query reached E5's 512-token limit.

## Source audit

| Subset | Source rows | Questions | Passages | Duration min / median / max |
| --- | ---: | ---: | ---: | --- |
| English | 900 | 898 | 488 | 12.6 / 36.7 / 112.2 s |
| Swahili | 900 | 898 | 488 | 21.1 / 55.6 / 170.6 s |

Both subsets have coverage for each sentence in all source rows. In each
subset, two rows (zero-based 401 and 779) contain duplicate choices after
trimming and case-folding. All 976 converted WAVs decoded. Selected source
takes use 16, 44.1 or 48 kHz.

The quality exceptions preserve valid short answer options such as `2`, audio
shared by questions about the same passage, and answer text shared across
language subsets. `XModBenchAT2TReranking` has the same quality-test exceptions.
Each retained question has four distinct normalized answers locally.
