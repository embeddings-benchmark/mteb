from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from datasets import Dataset
from torch.utils.data import DataLoader

from mteb._create_dataloaders import _custom_collate_fn
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.mocks.mock_tasks.create_mock_samples import create_mock_video_bytes
from mteb.models import ModelMeta
from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.modality_collators import (
    AudioCollator,
    FramesCollator,
    VideoCollator,
    frame_indices,
    sampled_frame_rate,
    seconds_to_samples,
    single_clip_dataloader,
)
from mteb.models.sentence_transformer_wrapper import (
    CrossEncoderWrapper,
    MultiVectorWrapper,
    SentenceTransformerEncoderWrapper,
    SparseEncoderWrapper,
)
from tests.mock_models import MockSentenceTransformer


def _video(fps: int, seconds: float = 1.0):
    pytest.importorskip("torchcodec")
    from torchcodec.decoders import VideoDecoder

    (clip,) = create_mock_video_bytes(
        np.random.default_rng(0), n=1, fps=fps, duration_s=seconds
    )
    return VideoDecoder(clip)


@pytest.mark.parametrize(
    ("n_source", "num_frames", "expected"),
    [
        # evenly spaced over the whole clip, not just its head
        (15, 8, [0, 2, 4, 6, 8, 10, 12, 14]),
        (300, 8, [0, 43, 85, 128, 171, 214, 256, 299]),
        # fewer source frames than requested: repeat to reach the count
        (5, 8, [0, 0, 1, 1, 2, 3, 3, 4]),
    ],
)
def test_frame_indices(n_source: int, num_frames: int, expected: list[int]) -> None:
    """Sample across the full clip and repeat frames when the clip is too short."""
    assert frame_indices(n_source, num_frames) == expected


@pytest.mark.parametrize(
    ("sampling", "expected"),
    [
        ({}, list(range(10))),
        ({"num_frames": 2}, [0, 9]),
        ({"fps": 2}, [0, 3, 6, 9]),
        ({"fps": 2, "max_frames": 2}, [0, 9]),
        ({"fps": 0.5}, [0]),
        ({"fps": 0.5, "min_frames": 4}, [0, 3, 6, 9]),
    ],
)
def test_resample_video(sampling, expected):
    """Check frame counts and source indices for fixed and FPS-based sampling."""
    frames, metadata = FramesCollator.resample_video(
        _video(fps=5, seconds=2), **sampling
    )
    assert metadata["frames_indices"] == expected
    assert len(frames) == len(expected)


def test_seconds_to_samples() -> None:
    assert seconds_to_samples(None, 16_000) is None
    assert seconds_to_samples(1.5, 16_000) == 24_000
    with pytest.raises(ValueError, match="must be positive"):
        seconds_to_samples(0, 16_000)


def test_single_clip_dataloader() -> None:
    rows = [{"audio": {"array": [float(i)], "sampling_rate": 16_000}} for i in range(5)]
    loader = DataLoader(rows, batch_size=2, collate_fn=_custom_collate_fn)  # type: ignore[arg-type]
    single = single_clip_dataloader(loader, "test")
    assert single.batch_size == 1
    assert len(single) == 5
    batches = list(single)
    assert [len(b["audio"]) for b in batches] == [1] * 5
    assert [b["audio"][0]["array"] for b in batches] == [[float(i)] for i in range(5)]


def test_audio_collator_rejects_non_positive_cap() -> None:
    audio = {"array": [0.0] * 10, "sampling_rate": 16_000}
    with pytest.raises(ValueError, match="must be positive"):
        AudioCollator.resample_audio(audio, target_sampling_rate=16_000, max_samples=0)


def test_video_collator_orders_modalities() -> None:
    """Prompts built in row order see text, video, audio, whatever the column order."""
    pytest.importorskip("torchaudio")
    row = {
        "id": "a",
        "audio": {"array": [0.0] * 10, "sampling_rate": 16_000},
        "video": _video(fps=4),
        "text": "caption",
    }
    batch = VideoCollator(target_sampling_rate=16_000, num_frames=2)([row])
    assert list(batch) == ["id", "text", "video", "video_metadata", "audio"]


def test_frames_collator_returns_video_timing() -> None:
    """Each video comes with its sampled frames' real timing."""
    collator = FramesCollator(fps=1.0, max_frames=4)
    batch = collator([{"video": _video(fps=30, seconds=10.0)}])
    assert len(batch["video"][0]) == 4
    assert batch["video_metadata"][0] == {
        "fps": 30.0,
        "total_num_frames": 300,
        "duration": 10.0,
        "frames_indices": [0, 100, 199, 299],
    }


def test_sampled_frame_rate_spans_the_source_clip() -> None:
    """A file of sampled frames written at this rate lasts as long as the source."""
    rate = sampled_frame_rate({"fps": 30.0, "frames_indices": [0, 100, 199, 299]})
    assert rate == pytest.approx(3 / (299 / 30), rel=1e-3)


def test_video_collator_skips_missing_modalities() -> None:
    """Mixed-modality datasets can have None for a row's audio or video."""
    pytest.importorskip("torchaudio")
    rows = [
        {"video": _video(fps=4), "audio": None},
        {"video": None, "audio": {"array": [0.0] * 10, "sampling_rate": 16_000}},
    ]
    batch = VideoCollator(target_sampling_rate=16_000, num_frames=2)(rows)
    assert batch["video_metadata"][0]["frames_indices"] == [0, 3]
    assert batch["audio"][0] is None
    assert batch["video"][1] is None
    assert batch["video_metadata"][1] is None


class _RecordingSentenceTransformer(MockSentenceTransformer):
    def encode(self, inputs, **kwargs: Any):
        self.inputs = inputs
        return super().encode(inputs, **kwargs)


@pytest.fixture(
    params=[SentenceTransformerEncoderWrapper, InstructSentenceTransformerModel]
)
def encoder(request):
    return request.param(
        _RecordingSentenceTransformer(), revision="unused", num_frames=2
    )


def _encode_sample(encoder, dataset, modalities):
    encoder.mteb_model_meta = ModelMeta.create_empty({"modalities": modalities})
    encoder.encode(
        DataLoader(dataset, collate_fn=_custom_collate_fn),
        task_metadata=MockRetrievalTask.metadata,
        hf_split="test",
        hf_subset="default",
    )
    (sample,) = encoder.model.inputs
    return sample


@pytest.mark.parametrize(
    ("modalities", "expected"),
    [
        (["text"], "caption"),
        (["text", "image"], {"text": "caption"}),
    ],
)
def test_text_with_unsupported_audio(encoder, modalities, expected):
    """Ignore audio and keep text explicitly labeled for multimodal models.

    Sentence Transformers can interpret a bare URL as media when the model
    supports images or video.
    """
    dataset = Dataset.from_dict({"text": ["caption"], "audio": ["unused"]})
    assert _encode_sample(encoder, dataset, modalities) == expected


def test_video_with_unsupported_audio(encoder):
    """Skip audio resampling and preserve the source timestamps of sampled frames.

    The audio placeholder would fail if the collator tried to resample it.
    """
    pytest.importorskip("torchcodec")
    from datasets import Video

    clips = create_mock_video_bytes(np.random.default_rng(0), n=1, fps=4)
    dataset = Dataset.from_dict({"video": clips, "audio": ["unused"]}).cast_column(
        "video", Video()
    )
    sample = _encode_sample(encoder, dataset, ["video"])
    assert set(sample) == {"video"}
    assert sample["video"]["video_metadata"]["frames_indices"] == [0, 3]
    assert sample["video"]["array"].equal(
        dataset[0]["video"].get_frames_at([0, 3]).data
    )


def _make_sibling_wrapper(wrapper_cls, modalities):
    wrapper = wrapper_cls.__new__(wrapper_cls)
    wrapper.mteb_model_meta = ModelMeta.create_empty({"modalities": modalities})
    wrapper.fps = None
    wrapper.max_frames = None
    wrapper.num_frames = 2
    wrapper.min_frames = 1
    wrapper.target_sampling_rate = None
    wrapper.max_samples = None
    wrapper.model_prompts = None
    wrapper.token_pooling = None
    wrapper.query_prefix = ""
    wrapper.passage_prefix = ""
    wrapper.model = _RecordingSentenceTransformer()
    if wrapper_cls is SparseEncoderWrapper:

        def sparse_encode(inputs, **kwargs: Any):
            import torch

            wrapper.model.inputs = inputs
            return torch.zeros((len(inputs), 2))

        wrapper.model.encode = sparse_encode
    elif wrapper_cls is MultiVectorWrapper:

        def multi_vector_encode(inputs, **kwargs: Any):
            import torch

            wrapper.model.inputs = inputs
            return [torch.zeros((1, 2)) for _ in inputs]

        wrapper.model.encode = multi_vector_encode
    return wrapper


def _run_sibling_wrapper(wrapper, dataset):
    loader = DataLoader(dataset, collate_fn=_custom_collate_fn)
    if isinstance(wrapper, CrossEncoderWrapper):
        (batch,) = list(wrapper._iter_inputs(loader, ""))
        (sample,) = batch
        return sample
    if isinstance(wrapper, SparseEncoderWrapper):
        wrapper.encode(
            loader,
            task_metadata=MockRetrievalTask.metadata,
            hf_split="test",
            hf_subset="default",
            show_progress_bar=False,
        )
    else:
        wrapper._encode(
            loader,
            task_metadata=MockRetrievalTask.metadata,
            hf_split="test",
            hf_subset="default",
            show_progress_bar=False,
        )
    (sample,) = wrapper.model.inputs
    return sample


@pytest.mark.parametrize(
    "wrapper_cls",
    [CrossEncoderWrapper, SparseEncoderWrapper, MultiVectorWrapper],
)
@pytest.mark.parametrize(
    ("unsupported_column", "modalities", "expected"),
    [
        ("audio", ["text"], "caption"),
        ("audio", ["text", "image"], {"text": "caption"}),
        ("image", ["text"], "caption"),
    ],
)
def test_sibling_wrappers_ignore_unsupported_modalities(
    wrapper_cls, unsupported_column, modalities, expected
):
    """Cross-encoder, sparse, and multi-vector wrappers must filter collators by model modalities."""
    if wrapper_cls is CrossEncoderWrapper and expected == {"text": "caption"}:
        # CrossEncoderWrapper._iter_inputs yields plain strings on the non-multimodal branch.
        expected = "caption"
    dataset = Dataset.from_dict({"text": ["caption"], unsupported_column: ["unused"]})
    wrapper = _make_sibling_wrapper(wrapper_cls, modalities)
    assert _run_sibling_wrapper(wrapper, dataset) == expected


@pytest.mark.parametrize(
    "wrapper_cls",
    [CrossEncoderWrapper, SparseEncoderWrapper, MultiVectorWrapper],
)
def test_sibling_wrappers_video_with_unsupported_audio(wrapper_cls):
    """Skip audio resampling when a video-only wrapper reads an audio+video dataset."""
    pytest.importorskip("torchcodec")
    from datasets import Video

    clips = create_mock_video_bytes(np.random.default_rng(0), n=1, fps=4)
    dataset = Dataset.from_dict({"video": clips, "audio": ["unused"]}).cast_column(
        "video", Video()
    )
    wrapper = _make_sibling_wrapper(wrapper_cls, ["video"])
    sample = _run_sibling_wrapper(wrapper, dataset)
    assert set(sample) == {"video"}
    assert sample["video"]["video_metadata"]["frames_indices"] == [0, 3]
    assert sample["video"]["array"].equal(
        dataset[0]["video"].get_frames_at([0, 3]).data
    )
