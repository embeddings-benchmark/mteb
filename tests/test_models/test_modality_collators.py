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
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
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


@pytest.mark.parametrize(
    ("orig_sr", "target_sr"),
    [(48_000, 16_000), (44_100, 16_000), (8_000, 16_000), (32_000, 48_000)],
)
def test_audio_collator_stereo_and_truncated_matches_full_resample(
    orig_sr: int, target_sr: int
) -> None:
    """Mono conversion and pre-trimming match resampling the full stereo clip first."""
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")

    rng = np.random.default_rng(0)
    waveform = rng.standard_normal((2, orig_sr * 4)).astype(np.float32)
    max_samples = target_sr

    expected = (
        torchaudio.transforms.Resample(orig_sr, target_sr)(torch.from_numpy(waveform))
        .numpy()
        .mean(axis=0)[:max_samples]
    )
    actual = AudioCollator.resample_audio(
        {"audio": {"array": waveform, "sampling_rate": orig_sr}},
        target_sampling_rate=target_sr,
        max_samples=max_samples,
    )

    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_audio_collator_caches_resampler() -> None:
    """Repeated calls with the same sample rates reuse one Resample transform."""
    pytest.importorskip("torchaudio")
    from mteb.models.modality_collators import _get_audio_resampler

    _get_audio_resampler.cache_clear()
    clip = {
        "audio": {"array": np.zeros(4_800, dtype=np.float32), "sampling_rate": 48_000}
    }
    AudioCollator.resample_audio(clip, target_sampling_rate=16_000)
    AudioCollator.resample_audio(clip, target_sampling_rate=16_000)
    info = _get_audio_resampler.cache_info()
    assert info.misses == 1
    assert info.hits == 1
    _get_audio_resampler.cache_clear()


def test_audio_collator_float16_and_int32_cap() -> None:
    """Stereo float16 preserves float32 precision and numpy int32 caps do not overflow."""
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")

    rng = np.random.default_rng(1)
    waveform = rng.uniform(-1.0, 1.0, size=(2, 48_000 * 2)).astype(np.float16)
    max_samples = np.int32(48_000)

    expected = (
        torchaudio.transforms.Resample(48_000, 16_000)(
            torch.from_numpy(waveform).float()
        )
        .numpy()
        .mean(axis=0)[: int(max_samples)]
    )
    actual = AudioCollator.resample_audio(
        {"audio": {"array": waveform, "sampling_rate": 48_000}},
        target_sampling_rate=16_000,
        max_samples=max_samples,  # type: ignore[arg-type]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="Sampling rate must be an integer"):
        AudioCollator.resample_audio(
            {"audio": {"array": waveform, "sampling_rate": 44_100.5}},
            target_sampling_rate=16_000,
        )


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


@pytest.mark.parametrize(
    "source_types",
    [
        [["chart"], ["table", "text"]],  # different lengths
        [["chart", "text"], ["table", "text"]],  # same length
        [[], ["table"]],
    ],
)
def test_collate_keeps_one_list_per_row(source_types: list[list[str]]):
    """A metadata column of lists, such as in Vidore2ESGReportsHLRetrieval, must not break batching."""
    dataset = Dataset.from_dict({"text": ["a", "b"], "source_type": source_types})
    (batch,) = DataLoader(dataset, batch_size=2, collate_fn=_custom_collate_fn)

    assert batch["text"] == ["a", "b"]
    assert batch["source_type"] == source_types
