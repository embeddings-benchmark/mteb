---
title: "Cleaning task data"
icon: lucide/brush-cleaning
---

# Cleaning Task Data

Some datasets have quality issues. A dataset may repeat the same document many times, or contain documents that are empty or too short to carry meaning. Both distort a benchmark: a duplicated document is scored twice, and an empty one is scored on nothing. The same goes for images, audio and video, e.g. a 1x1 pixel placeholder image or an audio clip cut to a fraction of a second.

## Spotting the issue

The descriptive statistics of a task are the quickest way to see this. They are published with the task, so you can inspect them without downloading the data:

```python
import mteb

task = mteb.get_task("MassiveIntentClassification", languages=["eng"])
stats = task.metadata.descriptive_stats["test"]["hf_subset_descriptive_stats"]["en"]

print(stats["num_samples"])  # 2974
print(stats["text_statistics"]["unique_texts"])  # 2970
print(stats["text_statistics"]["min_text_length"])  # 2
```

Fewer unique texts than samples means the split contains duplicates -- four of them here. A small `min_text_length` points the other way, at documents too short to be meaningful. For images, audio and video, look at `min_image_width`, `min_image_height` and `min_duration_seconds` instead.

For a task you are developing, compute the statistics yourself with [`task.calculate_descriptive_statistics()`][mteb.AbsTask.calculate_descriptive_statistics].

## Available filters

Each filter takes a task and returns a cleaned copy, leaving the task you passed in untouched. They cover every split and subset by default; see the linked reference for the arguments that narrow that down.

- [`remove_duplicates`][mteb.data_cleaning.remove_duplicates] removes [repeated samples](#removing-duplicates).
- [`remove_by_text_length`][mteb.data_cleaning.remove_by_text_length] removes [texts that are empty, too short or too long](#removing-samples-by-size).
- [`remove_by_image_size`][mteb.data_cleaning.remove_by_image_size], [`remove_by_audio_duration`][mteb.data_cleaning.remove_by_audio_duration] and [`remove_by_video_duration`][mteb.data_cleaning.remove_by_video_duration] do the same for [images, audio and video](#images-audio-and-video).
- [`remove_train_leakage`][mteb.data_cleaning.remove_train_leakage] removes [evaluation samples that are also in train](#removing-train-leakage).
- [`remove_conflicting_labels`][mteb.data_cleaning.remove_conflicting_labels] and [`remove_unlabeled`][mteb.data_cleaning.remove_unlabeled] remove [samples their label cannot score](#removing-samples-by-their-label).

Filters can be chained, e.g. `remove_by_text_length(remove_duplicates(task), min_length=1)`.

## Removing duplicates

[`remove_duplicates`][mteb.data_cleaning.remove_duplicates] drops repeated samples, keeping the first of each:

```python
from mteb.data_cleaning import remove_duplicates

cleaned = remove_duplicates(task)

print({split: len(data) for split, data in cleaned.dataset["en"].items()})
# {'train': 11468, 'test': 2970, 'validation': 2031}, from 11514 / 2974 / 2033
```

Two texts are duplicates when `normalization` rewrites both to the same string. It defaults to `str.strip`, so
only surrounding whitespace is ignored. Pass any function of your own to loosen that:

```python
import re


def casefold_text(text: str) -> str:
    """Also ignore case, so that "Wake me up!" and "wake me up!" match."""
    return text.strip().casefold()


def alphanumeric_text(text: str) -> str:
    """Also ignore punctuation and repeated whitespace, so that "e-mail" and "email" match."""
    return " ".join(re.sub(r"[^\w\s]", "", text.casefold()).split())


cleaned = remove_duplicates(task, normalization=casefold_text)
```

Text is compared exactly as written, and Unicode can spell an accented letter either as one code point or as a letter followed by a combining mark. Composing it with NFC lets duplicates that differ only in that match, which this task's Vietnamese split needs, as a fifth of its texts are decomposed:

```python
import unicodedata

cleaned = remove_duplicates(
    task, normalization=lambda text: unicodedata.normalize("NFC", text.strip())
)
# finds 98 duplicates in the Vietnamese train split that the default comparison misses
```

Duplicates are removed within each split, so a sample in both the train and the test split is kept in both. Name the splits a sample may not repeat in `reference_splits` to remove it across splits as well, leaving those splits as they are:

```python
# drop the test and validation samples that the train split already holds
cleaned = remove_duplicates(task, reference_splits=["train"])
```

Only text is normalized; images, audio and video are compared by an exact hash of their content, so the filter works on any task but does not match a re-encoded or rescaled copy of a sample. Retrieval tasks keep their relevance judgements valid: a judgement pointing at a removed duplicate moves to the copy that was kept. Their documents and queries are compared as the model reads them, so a document's title is part of its text, and two queries that differ only in their instruction are not duplicates.

## Removing samples by size

[`remove_by_text_length`][mteb.data_cleaning.remove_by_text_length] drops samples whose text falls outside `min_length` and `max_length`, either of which may be left out:

```python
from mteb.data_cleaning import remove_by_text_length

cleaned = remove_by_text_length(task, min_length=3)

print({split: len(data) for split, data in cleaned.dataset["en"].items()})
# {'train': 11511, 'test': 2973, 'validation': 2033}, from 11514 / 2974 / 2033
```

Texts are counted in characters without their surrounding whitespace, so `min_length=1` removes exactly the empty and whitespace-only ones. Pass `length_fn` to measure them differently, e.g. `lambda text: len(text.split())` to count words.

There is no default threshold, as what is too short depends on the task: the one-word texts of this one include `"s."`, but also terse yet genuine commands such as `"coffee"` and `"remind"`. An upper bound catches the other extreme, the outlier a corpus occasionally holds: MSMARCOv2 has a 1M character document against a 341 character average, and 137 of the 2667 text columns across MTEB have a maximum over 100 times their average.

### Thresholds depend on the writing system

A character carries more meaning in some scripts than in others, so a threshold does not travel between languages. In MassiveIntentClassification the median test text is 32 characters in English but 10 in Chinese, and `min_length=10` removes 1.8% of the English subset against 48.5% of the Chinese one. Counting words is worse: Chinese, Japanese and Thai leave no spaces between words, so a threshold of three words removes 99% of that Chinese subset.

Filter a multilingual task one language at a time, or give a quantile bound and let each language set its own:

```python
cleaned = remove_by_text_length(task, min_length=10, subsets=["en"])
cleaned = remove_by_text_length(cleaned, min_length=2, subsets=["zh-CN"])
```

Two details follow from counting code points rather than characters as a reader sees them. A zero-width space is not whitespace, so it survives `min_length=1`. And a vowel sign or virama counts on its own, so this task's Tamil texts measure 1.6 times, and its Thai texts 1.3 times, their length in characters -- which makes a threshold that much more permissive for them. Pass `length_fn` if either matters, e.g. `lambda text: len(regex.findall(r"\X", text))` to count characters.

### Bounds from the task's own distribution

Instead of a size, a bound can be given as a quantile of the task's own sizes, which needs no threshold of its own:

```python
cleaned = remove_by_text_length(task, min_quantile=0.05)  # about the shortest 5%
cleaned = remove_by_text_length(task, max_quantile=0.99)  # about the longest 1%
```

A quantile is taken per split, per subset and per compared column, and per side of a retrieval split, so a single call adapts to each language: on MassiveIntentClassification `min_quantile=0.05` removes between 2.6% and 4.8% of each subset, where `min_length=10` ranges from 1.3% of the Tamil subset to 48.5% of the Chinese one. It does always remove about that share, though, even from a split with nothing wrong with it, so prefer a size once you know what counts as too short.

### Images, audio and video

The other modalities have a filter of their own, each measuring its content the way the descriptive statistics do:

```python
from mteb.data_cleaning import (
    remove_by_audio_duration,
    remove_by_video_duration,
    remove_by_image_size,
)

cleaned = remove_by_image_size(task, min_size=32)  # width or height under 32 pixels
cleaned = remove_by_audio_duration(task, min_seconds=0.5, max_seconds=30)
cleaned = remove_by_video_duration(task, min_seconds=1.0)
```

An image counts as small by its shorter side, so `min_size=32` asks for 32 pixels in both directions; pass `size_fn` to measure it differently, e.g. `lambda image: image.width * image.height` for its area. Their thresholds need the same care as a text's: a 28x28 MNIST digit and a 0.1 second drum hit are small by nature, not broken.

### How samples are measured

A sample is removed when any of its values is too small, e.g. either sentence of a pair. Each filter only measures its own modality, so `remove_by_text_length` keeps the images of a task whatever their size. In a retrieval task a document is measured on its title and text together, and a query together with its instruction, as that is what the model reads. A document or query that combines modalities, such as a page image with its extracted text, is left alone, as one may carry what the other lacks. The relevance judgements of a removed document are dropped with it, and a query left without any relevant document is dropped as well, as it can no longer be scored.

## Removing train leakage

An evaluation sample that also sits in the train split may be one the model was trained on. [`remove_train_leakage`][mteb.data_cleaning.remove_train_leakage] drops those, leaving the train split as it is:

```python
from mteb.data_cleaning import remove_train_leakage

cleaned = remove_train_leakage(task)

print({split: len(data) for split, data in cleaned.dataset["en"].items()})
# {'train': 11514, 'test': 2953, 'validation': 2022}, from 11514 / 2974 / 2033
```

A sample leaks when all of its content columns match a train sample's, whatever their labels, as the same text under another label leaks just as much. The `samples_in_train` of a task's [descriptive statistics](#spotting-the-issue) counts how much leaks, so you can see it before downloading the data.

## Removing samples by their label

A sample whose content appears under two labels has no answer a model could get right, and one with no label cannot be scored at all:

```python
from mteb.data_cleaning import remove_conflicting_labels, remove_unlabeled

cleaned = remove_conflicting_labels(task)  # content carrying more than one label
cleaned = remove_unlabeled(task)  # samples carrying no label
```

[`remove_conflicting_labels`][mteb.data_cleaning.remove_conflicting_labels] removes every occurrence of a content that carries more than one label in the split, as none of them can be told to be the correct one. A list of labels is read as a set, so the same labels in another order agree. For content that the train split labels differently, use [`remove_train_leakage`](#removing-train-leakage).

[`remove_unlabeled`][mteb.data_cleaning.remove_unlabeled] removes the samples whose label is `None`, a `NaN`, an empty text or an empty list.

## Downsampling a retrieval dataset

Choose which part of the run you want to speed up. Fewer queries reduce search and scoring time. Fewer documents reduce indexing time, but also change which documents compete for each query.

### Downsample documents without changing the queries

Pass only `max_documents` to [`sample_retrieval_queries`][mteb.data_cleaning.sample_retrieval_queries] to build a smaller index for the same queries. The limit applies separately to each split of each subset. The original task stays unchanged.

```python
import mteb
from mteb.data_cleaning import sample_retrieval_queries

task = mteb.get_task("SciFact")
task.load_data()
smaller_index = sample_retrieval_queries(task, max_documents=2000, seed=42)

original = task.dataset["default"]["test"]
reduced = smaller_index.dataset["default"]["test"]
assert len(reduced["corpus"]) <= 2000
assert list(reduced["queries"]["id"]) == list(original["queries"]["id"])
assert reduced["relevant_docs"] == original["relevant_docs"]
kept = set(reduced["corpus"]["id"])
assert all(kept.issuperset(docs) for docs in reduced["relevant_docs"].values())
```

The helper first keeps every judged document, including those with a score of zero, and every reranking candidate. It fills remaining slots by sampling without replacement. If these required documents exceed the limit, increase `max_documents` or also limit the queries.

### Downsample queries with the full corpus

To keep the same search space, limit only the queries.

```python
sampled = sample_retrieval_queries(task, max_queries=50, seed=42)
split = sampled.dataset["default"]["test"]
print(len(split["queries"]), len(split["corpus"]))
```

Each selected query keeps its relevance judgements and, for reranking, its ordered candidates. For an aggregate such as `CQADupstackRetrieval`, apply the helper to each member of `task.tasks`.

### Downsample both queries and documents

If building the index is expensive, set `max_documents`. Use the same task revision, query limit and seed to keep the same queries while reducing the corpus.

```python
small = sample_retrieval_queries(task, max_queries=50, max_documents=1000, seed=42)
reduced = small.dataset["default"]["test"]
assert list(reduced["queries"]["id"]) == list(split["queries"]["id"])
print(len(reduced["corpus"]), small.metadata.name)
```

Sampling happens after the task loads, so it does not reduce the initial download. A smaller corpus can make retrieval easier. Use the sampled task for local experiments and the full task for leaderboard submissions.

## Cleaning produces a new task

A cleaned task is a different task, so it is given an id of its own rather than reusing the published one:

```python
cleaned = remove_duplicates(task)

print(task.metadata.name)  # MassiveIntentClassification
print(cleaned.metadata.name)  # MassiveIntentClassification (remove_duplicates)
```

Each filter adds its name to the list, so applying a second one gives `MassiveIntentClassification (remove_duplicates, remove_by_text_length)`. The task you passed in keeps its own name, and `adapted_from` on the copy records where the data came from.

That id is what keeps the result honest. You evaluate a cleaned task as usual, and its scores are recorded against the cleaned id rather than against the published dataset:

```python
results = mteb.evaluate(model, [cleaned])
print(results[0].task_name)  # MassiveIntentClassification (remove_duplicates)
```

!!! note
    As cleaning the dataset changes the score, we do not accept scores from modified datasets on the
    [leaderboard](https://leaderboard.mteb.org/). We do however allow a cleaned version of a
    dataset to be [submitted to MTEB](../../contributing/adding_a_dataset.md#improving-or-cleaning-a-task).
