from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, TypeVar

from tqdm.auto import tqdm

from mteb._content_hashes import (
    MODALITY_HASH_FNS,
    compute_audio_hashes,
    compute_image_hashes,
    compute_text_hashes,
    compute_video_hashes,
)
from mteb.types.statistics import (
    AudioStatistics,
    ImageStatistics,
    LabelStatistics,
    PairModalityStatistics,
    RelevantDocsStatistics,
    ScoreStatistics,
    SingleInputModalityStatistics,
    TextStatistics,
    TopRankedStatistics,
    VideoStatistics,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Container, Iterable, Mapping

    from PIL import Image
    from torchcodec.decoders import VideoDecoder  # type: ignore[attr-defined]

    from mteb.types import Modalities, TopRankedDocumentsType
    from mteb.types._encoder_io import AudioInputItem


def _audio_duration_seconds(audio: AudioInputItem) -> float:
    """The duration of an audio clip in seconds."""
    return len(audio["array"]) / audio["sampling_rate"]


_T = TypeVar("_T")


def _all_or_none(values: list[_T | None]) -> list[_T] | None:
    """Return `values` if none of them is missing, otherwise None."""
    known = [value for value in values if value is not None]
    return known if len(known) == len(values) else None


def _video_duration_seconds(video: VideoDecoder) -> float | None:
    """The duration of a video in seconds, from its container or else from its frame count and rate, if known."""
    meta = video.metadata
    if meta.duration_seconds is not None:
        return meta.duration_seconds
    if meta.num_frames is not None and meta.average_fps:
        return meta.num_frames / meta.average_fps
    return None


def calculate_text_statistics(
    texts: list[str],
    hashes: list[str] | None = None,
) -> TextStatistics:
    """Calculate descriptive statistics for a list of texts.

    Args:
        texts: List of texts to analyze.
        hashes: Optional pre-computed identity keys (from `compute_text_hashes`).
            When provided the function skips recomputing them.

    Returns:
        TextStatistics: A dictionary containing the descriptive statistics.
    """
    if hashes is None:
        hashes = compute_text_hashes(texts)
    lengths = [len(text) for text in texts]
    return TextStatistics(
        total_text_length=sum(lengths),
        min_text_length=min(lengths),
        average_text_length=sum(lengths) / len(lengths),
        max_text_length=max(lengths),
        unique_texts=len(set(hashes)),
    )


def is_black_or_white_image(image: Image.Image) -> bool:
    """Return whether the image is pure black or pure white once converted to RGB."""
    extrema = image.convert("RGB").getextrema()
    return all(band == (0, 0) for band in extrema) or all(
        band == (255, 255) for band in extrema
    )


def compute_black_or_white_image_flags(
    images: list[Image.Image], max_workers: int | None = None
) -> list[bool]:
    """Return a per-image flag saying whether that image is pure black or white.

    The flags can be matched to corpus IDs to inspect relevant documents.
    """
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(executor.map(is_black_or_white_image, images))


def count_queries_with_all_gold_black_or_white(
    relevant_docs: Mapping[str, Mapping[str, int]],
    black_or_white_doc_ids: Container[str],
) -> int:
    """Count queries whose positive judgments all reference pure black/white images."""
    count = 0
    for docs in relevant_docs.values():
        gold = [doc_id for doc_id, score in docs.items() if score > 0]
        if gold and all(doc_id in black_or_white_doc_ids for doc_id in gold):
            count += 1
    return count


def calculate_image_statistics(
    images: list[Image.Image],
    hashes: list[str] | None = None,
    black_or_white_flags: list[bool] | None = None,
    max_workers: int | None = None,
) -> ImageStatistics:
    """Calculate descriptive statistics for a list of images.

    Args:
        images: List of images to analyze. Each image should have a ``size``
            attribute returning ``(width, height)``.
        hashes: Optional pre-computed MD5 hashes (from `compute_image_hashes`).
            When provided the function skips recomputing them.
        black_or_white_flags: Optional pre-computed flags (from
            `compute_black_or_white_image_flags`). When provided the function
            skips recomputing them.
        max_workers: Maximum number of worker threads for parallel hash computation.

    Returns:
        ImageStatistics: A dictionary containing the descriptive statistics.
    """
    if hashes is None:
        hashes = compute_image_hashes(images, max_workers=max_workers)
    if black_or_white_flags is None:
        black_or_white_flags = compute_black_or_white_image_flags(
            images, max_workers=max_workers
        )
    img_widths, img_heights = [], []
    for img in tqdm(images, desc="Computing image statistics"):
        width, height = img.size
        img_heights.append(height)
        img_widths.append(width)

    return ImageStatistics(
        min_image_width=min(img_widths),
        average_image_width=sum(img_widths) / len(img_widths),
        max_image_width=max(img_widths),
        min_image_height=min(img_heights),
        average_image_height=sum(img_heights) / len(img_heights),
        max_image_height=max(img_heights),
        unique_images=len(set(hashes)),
        black_or_white_images=sum(black_or_white_flags),
    )


def calculate_audio_statistics(
    audios: list[AudioInputItem],
    hashes: list[str] | None = None,
    max_workers: int | None = None,
) -> AudioStatistics:
    """Calculate descriptive statistics for a list of audio clips.

    Args:
        audios: List of audio clips to analyze. Each clip must have ``array``
            and ``sampling_rate`` keys.
        hashes: Optional pre-computed MD5 hashes (from `compute_audio_hashes`).
            When provided the function skips recomputing them.
        max_workers: Maximum number of worker threads for parallel hash computation.

    Returns:
        A dictionary containing the descriptive statistics.
    """
    if hashes is None:
        hashes = compute_audio_hashes(audios, max_workers=max_workers)
    audio_lengths = []
    sampling_rates: dict[int, int] = defaultdict(int)

    for audio in tqdm(audios, desc="Computing audio statistics"):
        audio_lengths.append(_audio_duration_seconds(audio))
        sampling_rates[audio["sampling_rate"]] += 1

    return AudioStatistics(
        total_duration_seconds=sum(audio_lengths),
        min_duration_seconds=min(audio_lengths),
        average_duration_seconds=sum(audio_lengths) / len(audio_lengths),
        max_duration_seconds=max(audio_lengths),
        unique_audios=len(set(hashes)),
        average_sampling_rate=(
            sum(rate * count for rate, count in sampling_rates.items()) / len(audios)
        ),
        sampling_rates=dict(sampling_rates),
    )


def calculate_video_statistics(  # noqa: PLR0914
    videos: list[VideoDecoder],
    hashes: list[str] | None = None,
    max_workers: int | None = None,
) -> VideoStatistics:
    """Calculate descriptive statistics for a list of video clips.

    Args:
        videos: List of VideoDecoder objects to analyze.
        hashes: Optional pre-computed MD5 hashes (from `compute_video_hashes`).
            When provided the function skips decoding the first frame again, which
            is the most expensive part of this function.
        max_workers: Maximum number of worker threads for parallel hash computation.

    Returns:
        A dictionary containing the descriptive statistics.
    """
    if hashes is None:
        hashes = compute_video_hashes(videos, max_workers=max_workers)
    durations: list[float | None] = []
    frames_counts: list[int | None] = []
    widths: list[int | None] = []
    heights: list[int | None] = []
    fps_counts: dict[int, int] = defaultdict(int)
    resolution_counts: dict[str, int] = defaultdict(int)

    for video in tqdm(videos, desc="Computing video statistics"):
        meta = video.metadata

        num_frames = meta.num_frames
        avg_fps = meta.average_fps

        durations.append(_video_duration_seconds(video))
        frames_counts.append(num_frames)
        widths.append(meta.width)
        heights.append(meta.height)
        if avg_fps is not None:
            fps_counts[round(avg_fps)] += 1
        if meta.width is not None and meta.height is not None:
            resolution_counts[f"{meta.width}x{meta.height}"] += 1

    n = len(videos)
    all_durations = _all_or_none(durations)
    all_frames = _all_or_none(frames_counts)
    all_widths = _all_or_none(widths)
    all_heights = _all_or_none(heights)
    has_all_fps = len(fps_counts) > 0 and sum(fps_counts.values()) == n
    has_all_resolutions = sum(resolution_counts.values()) == n

    if has_all_resolutions:
        resolutions_wh = [
            (int(r.split("x")[0]), int(r.split("x")[1])) for r in resolution_counts
        ]
        min_resolution: tuple[int, int] | None = min(
            resolutions_wh, key=lambda r: r[0] * r[1]
        )
        max_resolution: tuple[int, int] | None = max(
            resolutions_wh, key=lambda r: r[0] * r[1]
        )
    else:
        min_resolution = None
        max_resolution = None

    return VideoStatistics(
        total_duration_seconds=(
            sum(all_durations) if all_durations is not None else None
        ),
        total_frames=sum(all_frames) if all_frames is not None else None,
        min_width=min(all_widths) if all_widths is not None else None,
        average_width=sum(all_widths) / n if all_widths is not None else None,
        max_width=max(all_widths) if all_widths is not None else None,
        min_height=min(all_heights) if all_heights is not None else None,
        average_height=sum(all_heights) / n if all_heights is not None else None,
        max_height=max(all_heights) if all_heights is not None else None,
        min_duration_seconds=min(all_durations) if all_durations is not None else None,
        average_duration_seconds=(
            sum(all_durations) / n if all_durations is not None else None
        ),
        max_duration_seconds=max(all_durations) if all_durations is not None else None,
        unique_videos=len(set(hashes)),
        average_fps=(
            sum(rate * count for rate, count in fps_counts.items()) / n
            if has_all_fps
            else None
        ),
        fps=dict(fps_counts),
        min_resolution=min_resolution,
        average_resolution=(
            (sum(all_widths) / n, sum(all_heights) / n)
            if all_widths is not None and all_heights is not None
            else None
        ),
        max_resolution=max_resolution,
        resolutions=dict(resolution_counts),
    )


def calculate_label_statistics(labels: list[int | list[int]]) -> LabelStatistics:
    """Calculate descriptive statistics for a list of labels.

    Args:
        labels: List of labels, where each label can be an integer or a list of integers (for multilabel classification).

    Returns:
        LabelStatistics: A dictionary containing the descriptive statistics.

    """
    total_labels: list[int | None] = []
    label_len: list[int] = []
    for label in labels:
        if isinstance(label, list):
            # multilabel classification, where a text without labels counts as a `None` label
            label_len.append(len(label))
            if label:
                total_labels.extend(label)
            else:
                total_labels.append(None)
        else:
            label_len.append(1)
            total_labels.append(label)

    label_count = Counter(total_labels)
    return LabelStatistics(
        min_labels_per_text=min(label_len),
        average_label_per_text=sum(label_len) / len(labels),
        max_labels_per_text=max(label_len),
        unique_labels=len(label_count),
        labels={
            str(label): {
                "count": value,
            }
            for label, value in label_count.items()
        },
    )


def calculate_score_statistics(scores: list[int | float]) -> ScoreStatistics:
    """Calculate descriptive statistics for a list of scores.

    Args:
        scores: List of scores to analyze.

    Returns:
        ScoreStatistics: A dictionary containing the descriptive statistics.
    """
    return ScoreStatistics(
        min_score=min(scores),
        avg_score=sum(scores) / len(scores),
        max_score=max(scores),
    )


def calculate_top_ranked_statistics(
    top_ranked: TopRankedDocumentsType,
    query_ids: set[str],
    relevant_docs: Mapping[str, Mapping[str, int]],
) -> TopRankedStatistics:
    """Count candidates for all queries and matches for queries with positive judgments."""
    counts = []
    relevant_counts = []
    without_candidates = 0
    missing_relevant = 0
    for qid in query_ids:
        candidates = top_ranked.get(qid) or []
        counts.append(len(candidates))
        judgments = relevant_docs.get(qid, {})
        relevant_ids = {doc_id for doc_id, score in judgments.items() if score > 0}
        matched = len(relevant_ids.intersection(candidates))
        if relevant_ids:
            relevant_counts.append(matched)
        if candidates:
            missing_relevant += len(relevant_ids) - matched
        elif judgments:
            without_candidates += 1

    total = sum(counts)
    return TopRankedStatistics(
        num_top_ranked=total,
        num_queries_without_candidates=without_candidates,
        num_relevant_docs_not_in_top_ranked=missing_relevant,
        min_top_ranked_per_query=min(counts),
        average_top_ranked_per_query=total / len(counts),
        max_top_ranked_per_query=max(counts),
        min_relevant_docs_in_top_ranked_per_query=min(relevant_counts, default=None),
        average_relevant_docs_in_top_ranked_per_query=(
            sum(relevant_counts) / len(relevant_counts) if relevant_counts else None
        ),
        max_relevant_docs_in_top_ranked_per_query=max(relevant_counts, default=None),
    )


def calculate_relevant_docs_statistics(
    relevant_docs: Mapping[str, Mapping[str, int]],
    query_ids: Iterable[str],
    corpus_ids: Iterable[str],
    black_or_white_doc_ids: Container[str] | None = None,
) -> RelevantDocsStatistics:
    """Count positive judgments for relevance and check all judgments for missing IDs."""
    qrel_query_ids = set(relevant_docs)
    qrel_corpus_ids: set[str] = set()
    relevant_corpus_ids: set[str] = set()
    qrels_lengths = []
    for docs in relevant_docs.values():
        qrel_corpus_ids.update(docs)
        relevant_ids = [doc_id for doc_id, score in docs.items() if score > 0]
        relevant_corpus_ids.update(relevant_ids)
        qrels_lengths.append(len(relevant_ids))
    qrels_per_doc = sum(qrels_lengths) / len(relevant_docs)

    return RelevantDocsStatistics(
        num_relevant_docs=sum(qrels_lengths),
        min_relevant_docs_per_query=min(qrels_lengths),
        average_relevant_docs_per_query=qrels_per_doc,
        max_relevant_docs_per_query=max(qrels_lengths),
        unique_relevant_docs=len(relevant_corpus_ids),
        num_missing_query_ids=len(qrel_query_ids.difference(query_ids)),
        num_missing_corpus_ids=len(qrel_corpus_ids.difference(corpus_ids)),
        queries_with_all_gold_black_or_white=(
            count_queries_with_all_gold_black_or_white(
                relevant_docs, black_or_white_doc_ids
            )
            if black_or_white_doc_ids is not None
            else 0
        ),
    )


def calculate_single_input_modality_statistics(
    col_inputs: dict[Modalities, list[Any]],
    hashes: dict[str, list[str]] | None = None,
    image_black_or_white_flags: list[bool] | None = None,
    max_workers: int | None = None,
) -> SingleInputModalityStatistics:
    """Compute per-modality statistics for a single-input dataset."""
    _hashes = hashes or {}
    return SingleInputModalityStatistics(
        text_statistics=(
            calculate_text_statistics(col_inputs["text"], hashes=_hashes.get("text"))
            if "text" in col_inputs
            else None
        ),
        image_statistics=(
            calculate_image_statistics(
                col_inputs["image"],
                hashes=_hashes.get("image"),
                black_or_white_flags=image_black_or_white_flags,
                max_workers=max_workers,
            )
            if "image" in col_inputs
            else None
        ),
        audio_statistics=(
            calculate_audio_statistics(
                col_inputs["audio"],
                hashes=_hashes.get("audio"),
                max_workers=max_workers,
            )
            if "audio" in col_inputs
            else None
        ),
        video_statistics=(
            calculate_video_statistics(
                col_inputs["video"],
                hashes=_hashes.get("video"),
                max_workers=max_workers,
            )
            if "video" in col_inputs
            else None
        ),
    )


_STAT_FN: dict[str, Any] = {
    "text": calculate_text_statistics,
    "image": calculate_image_statistics,
    "audio": calculate_audio_statistics,
    "video": calculate_video_statistics,
}


def _compute_side_statistics(
    col_modalities: Mapping[str, str],
    load_col: Callable[[str], list[Any]],
    n: int,
    max_workers: int | None = None,
) -> tuple[dict[str, Any], list[list[str]]]:
    """Compute per-modality statistics and per-row hashes for one side of a pair.

    Args:
        col_modalities: ``{column_name: modality}`` mapping describing which
            dataset columns carry which modalities for this side.
        load_col: Callable that loads a column by name from the dataset.
        n: Number of samples.
        max_workers: Maximum number of worker threads for hash computation.

    Returns a dict mapping ``{modality}_statistics`` keys to computed statistics
    objects (``None`` for absent modalities), and a list of per-row hash lists
    for use in unique-pair counting.
    """
    stats: dict[str, Any] = {
        "text_statistics": None,
        "image_statistics": None,
        "audio_statistics": None,
        "video_statistics": None,
    }
    all_hashes: list[list[str]] = [[] for _ in range(n)]
    for col, modality in col_modalities.items():
        data = load_col(col)
        hashes = MODALITY_HASH_FNS[modality](data, max_workers=max_workers)
        stats[f"{modality}_statistics"] = _STAT_FN[modality](data, hashes=hashes)
        for i, h in enumerate(hashes):
            all_hashes[i].append(h)
    return stats, all_hashes


def calculate_pair_modality_statistics(
    col_modalities1: Mapping[str, str],
    col_modalities2: Mapping[str, str],
    load_col: Callable[[str], list[Any]],
    n: int,
    max_workers: int | None = None,
    symmetric: bool = False,
) -> PairModalityStatistics:
    """Compute per-modality statistics for a paired dataset.

    This is shared between STS and PairClassification tasks.

    Args:
        col_modalities1: ``{column_name: modality}`` for side 1.
        col_modalities2: ``{column_name: modality}`` for side 2.
        load_col: Callable that loads a column by name from the dataset split.
        n: Number of samples.
        max_workers: Maximum number of worker threads for hash computation.
        symmetric: Whether swapping the two sides represents the same pair.
    """
    s1, all_h1 = _compute_side_statistics(
        col_modalities1, load_col, n, max_workers=max_workers
    )
    s2, all_h2 = _compute_side_statistics(
        col_modalities2, load_col, n, max_workers=max_workers
    )
    pairs = ((tuple(r1), tuple(r2)) for r1, r2 in zip(all_h1, all_h2, strict=True))
    if symmetric:
        unique_pairs = len(
            {(left, right) if left <= right else (right, left) for left, right in pairs}
        )
    else:
        unique_pairs = len(set(pairs))

    return PairModalityStatistics(
        text1_statistics=s1["text_statistics"],
        text2_statistics=s2["text_statistics"],
        image1_statistics=s1["image_statistics"],
        image2_statistics=s2["image_statistics"],
        audio1_statistics=s1["audio_statistics"],
        audio2_statistics=s2["audio_statistics"],
        video1_statistics=s1["video_statistics"],
        video2_statistics=s2["video_statistics"],
        unique_pairs=unique_pairs,
    )


def _count_samples_in_train(
    test_hashes: dict[str, list[str]],
    train_hashes: dict[str, list[str]] | None,
) -> int | None:
    """Count unique test samples (by row-tuple hash) that also appear in the train split.

    Args:
        test_hashes: Per-modality hash lists for the test split (from `_compute_modality_hashes`).
        train_hashes: Per-modality hash lists for the train split, or ``None`` when
            the evaluated split *is* the train split.

    Returns:
        Number of unique test row-tuples present in train, or ``None``.
    """
    if train_hashes is None:
        return None
    mods = sorted(test_hashes.keys())
    n_test = len(test_hashes[mods[0]])
    n_train = len(train_hashes[mods[0]])
    test_keys = {tuple(test_hashes[m][i] for m in mods) for i in range(n_test)}
    train_keys = {tuple(train_hashes[m][i] for m in mods) for i in range(n_train)}
    return len(test_keys & train_keys)
