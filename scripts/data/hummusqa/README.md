# HumMusQA in MTEB

HumMusQAAT2TReranking ranks the four original answers to an English listening
question about a specific released excerpt. The evaluator uses one positive
qrel per question and accuracy at rank one. A document ID identifies its exact
answer string. Each candidate list is ordered by a hash of the query and
document IDs, independently of the label.

The loader uses the authors' pinned Hub export. The source audit joins all
320 authoritative Zenodo rows to the Jamendo track manifest, checks the Hub
annotations and matching excerpt bytes, and decodes the retained recordings.
There are 82 usable questions across 59 excerpt windows and 28 recordings.
Question q212_336086 has a blank third distractor in Zenodo, exported as "nan"
on the Hub. The released MP3 for q38_337998 is 59.940 seconds long for its
60-second nominal window. The loader preserves the released bytes.

The annotations are CC BY 4.0. Recordings keep their exact track licenses,
including jurisdiction where applicable. Only CC BY and CC BY-SA tracks enter
the task. The audit exports an attribution record per retained track and a
provenance record with source window and audio checksum per retained question.
It also lists each exclusion. The standard evaluator passes the question,
decoded audio, and an opaque query ID to the encoder. It uses the ID to look
up the candidate list and qrel. The audit maps those IDs back to the source.

## Run with MTEB

Install FFmpeg shared libraries for TorchCodec, then install the audio and
development dependencies with `uv sync --extra audio --group dev`. The normal
MTEB entry point downloads and caches the authors' pinned public Parquet
(about 454 MiB). Run from the repository root.

```bash
source .venv/bin/activate
out_dir="$(mktemp -d)"
mteb run -t HumMusQAAT2TReranking -m mteb/baseline-random-encoder \
  --device cpu --batch-size 4 --no-co2-tracker \
  --output-folder "$out_dir/random" --prediction-folder "$out_dir/random/predictions"
pytest -q tests/test_tasks/test_task_quality.py
pytest -q tests/test_tasks/test_metadata.py -k HumMusQAAT2TReranking
```

## Reproduce the audit and controls

Run these commands in the same shell to regenerate the provenance records,
descriptive statistics, and all four baseline results.

```bash
data_dir="$(mktemp -d)"
zenodo="https://zenodo.org/records/18462524/files"
hub="https://huggingface.co/datasets/mtg-upf/HumMusQA/resolve/ca7bad071bde0b27e55eca050f2e88b49ae01f56"

for file in HumMusQA.csv metadata.csv audio_excerpts.zip; do
  curl -fL "$zenodo/$file" -o "$data_dir/$file"
done
curl -fL "$hub/data/test-00000-of-00001.parquet" -o "$data_dir/hummusqa.parquet"
python -m scripts.data.hummusqa.audit \
  "$data_dir" "$data_dir/hummusqa.parquet" "$out_dir/audit"

python -c 'import mteb; mteb.get_task("HumMusQAAT2TReranking").calculate_descriptive_statistics(overwrite_results=True)'
python -m scripts.data.hummusqa.baselines \
  "$out_dir/audit/excerpts.csv" "$out_dir/baselines"
```

The registered CLAP wrapper adds the normalized audio and text embeddings
and ranks answers by cosine similarity. The question-only control uses
CLAP's text tower. The shuffled control permutes the 82 released audio entries
with seed 42, constraining every replacement to come from a different track.
All four runs use the same questions, candidates, and qrels. The coverage
record measures each waveform passed to CLAP at 48 kHz and records the three
local crop offsets chosen by its native feature extractor. The extractor
also provides a downsampled mel view of the entire excerpt.
