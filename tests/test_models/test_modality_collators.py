from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, call

import numpy as np
import pytest
import sentence_transformers
from torch.utils.data import DataLoader

from mteb._create_dataloaders import _custom_collate_fn
from mteb.mocks.mock_tasks import MockRetrievalTask
from mteb.models import ModelMeta
from mteb.models.instruct_wrapper import InstructSentenceTransformerModel
from mteb.models.modality_collators import (
    AudioCollator,
    FramesCollator,
    VideoCollator,
    sampled_frame_rate,
    seconds_to_samples,
    single_clip_dataloader,
)
from mteb.types import PromptType


class _StubDecoder:
    """Minimal VideoDecoder stand-in: returns the requested indices as frames."""

    def __init__(self, num_frames: int, seconds: float) -> None:
        self.metadata = SimpleNamespace(
            num_frames=num_frames,
            end_stream_seconds=seconds,
            average_fps=num_frames / seconds,
        )

    def get_frames_at(self, indices: list[int]) -> SimpleNamespace:
        return SimpleNamespace(data=list(indices))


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
def test_resample_video_fixed_frames(
    n_source: int, num_frames: int, expected: list[int]
) -> None:
    video = _StubDecoder(n_source, seconds=10.0)
    assert FramesCollator.resample_video(video, num_frames=num_frames)[0] == expected


def test_resample_video_fps_spans_clip_and_respects_cap() -> None:
    video = _StubDecoder(300, seconds=10.0)
    frames = FramesCollator.resample_video(video, fps=2.0)[0]
    assert len(frames) == 20
    assert frames[0] == 0
    assert frames[-1] == 299
    capped = FramesCollator.resample_video(video, fps=2.0, max_frames=8)[0]
    assert capped == [0, 43, 85, 128, 171, 214, 256, 299]


def test_resample_video_without_sampling_keeps_all_frames() -> None:
    video = _StubDecoder(12, seconds=1.0)
    assert FramesCollator.resample_video(video)[0] == list(range(12))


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


def test_resample_video_fps_min_frames() -> None:
    video = _StubDecoder(30, seconds=1.2)
    # default: one frame per second, as before
    assert FramesCollator.resample_video(video, fps=1.0)[0] == [0]
    # opt-in floor for processors that need more frames (Qwen3-VL)
    frames = FramesCollator.resample_video(video, fps=1.0, min_frames=4)[0]
    assert frames == [0, 10, 19, 29]


def test_video_collator_orders_modalities() -> None:
    """Prompts built in row order see text, video, audio, whatever the column order."""
    pytest.importorskip("torchaudio")
    row = {
        "id": "a",
        "audio": {"array": [0.0] * 10, "sampling_rate": 16_000},
        "video": _StubDecoder(4, seconds=1.0),
        "text": "caption",
    }
    batch = VideoCollator(target_sampling_rate=16_000, num_frames=2)([row])
    assert list(batch) == ["id", "text", "video", "video_metadata", "audio"]


def test_frames_collator_returns_video_timing() -> None:
    """Each video comes with its sampled frames' real timing."""
    collator = FramesCollator(fps=1.0, max_frames=4)
    batch = collator([{"video": _StubDecoder(300, seconds=10.0)}])
    assert batch["video"][0] == [0, 100, 199, 299]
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
        {"video": _StubDecoder(4, seconds=1.0), "audio": None},
        {"video": None, "audio": {"array": [0.0] * 10, "sampling_rate": 16_000}},
    ]
    batch = VideoCollator(target_sampling_rate=16_000, num_frames=2)(rows)
    assert batch["video"][0] == [0, 3]
    assert batch["audio"][0] is None
    assert batch["video"][1] is None
    assert batch["video_metadata"][1] is None


class _ModalityRows(list[dict[str, Any]]):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        super().__init__(rows)
        self.features = rows[0].keys()


@pytest.fixture
def instruct_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[InstructSentenceTransformerModel, Mock]:
    encode = Mock(side_effect=lambda inputs, **kwargs: np.ones((len(inputs), 1)))
    mock_model = SimpleNamespace(encode=encode)
    monkeypatch.setattr(
        sentence_transformers, "SentenceTransformer", Mock(return_value=mock_model)
    )
    wrapper = InstructSentenceTransformerModel(
        "unused",
        revision="unused",
        instruction_template="Instruct: {instruction}",
        prompts_dict={"query": "Find matching documents"},
        num_frames=2,
    )
    return wrapper, encode


@pytest.fixture
def resample_audio(monkeypatch: pytest.MonkeyPatch) -> Mock:
    resample = Mock(side_effect=lambda row, **kwargs: np.asarray(row["audio"]["array"]))
    monkeypatch.setattr(AudioCollator, "resample_audio", staticmethod(resample))
    return resample


def _instruct_encode(
    model: InstructSentenceTransformerModel, loader: DataLoader
) -> np.ndarray:
    return model.encode(
        loader,
        task_metadata=MockRetrievalTask.metadata,
        hf_split="test",
        hf_subset="default",
        prompt_type=PromptType.query,
    )


_ENCODE_PROMPT = "Instruct: Find matching documents"
_VIDEO_INPUT = {
    "array": [0, 3],
    "video_metadata": {
        "fps": 4.0,
        "total_num_frames": 4,
        "duration": 1.0,
        "frames_indices": [0, 3],
    },
}


@pytest.mark.parametrize(
    ("modality", "value"),
    [
        pytest.param("image", "image-placeholder", id="image"),
        pytest.param("audio", {"array": [0.0], "sampling_rate": 16_000}, id="audio"),
        pytest.param("video", _StubDecoder(4, seconds=1.0), id="video"),
    ],
)
def test_instruct_text_encoder_ignores_unsupported_modality(
    instruct_encoder, resample_audio, modality, value
) -> None:
    model, encode = instruct_encoder
    model.mteb_model_meta = ModelMeta.create_empty({"modalities": ["text"]})
    texts = ["first", "second"]
    loader = DataLoader(
        _ModalityRows([{"text": text, modality: value} for text in texts]),
        batch_size=1,
        collate_fn=_custom_collate_fn,
    )

    embeddings = _instruct_encode(model, loader)

    encode.assert_called_once_with(texts, prompt=_ENCODE_PROMPT)
    assert loader.collate_fn is _custom_collate_fn
    resample_audio.assert_not_called()
    assert embeddings.shape == (2, 1)


@pytest.mark.parametrize(
    "with_text", [False, True], ids=["video-audio", "video-audio-text"]
)
def test_instruct_video_encoder_ignores_unsupported_audio(
    instruct_encoder, resample_audio, with_text
) -> None:
    model, encode = instruct_encoder
    model.mteb_model_meta = ModelMeta.create_empty(
        {"modalities": ["image", "text", "video"]}
    )
    rows, expected_calls = [], []
    for text in ["first", "second"]:
        text_fields = {"text": text} if with_text else {}
        rows.append(
            {
                "audio": {"array": [0.0], "sampling_rate": 16_000},
                "video": _StubDecoder(4, seconds=1.0),
                **text_fields,
            }
        )
        expected_calls.append(
            call([{"video": _VIDEO_INPUT, **text_fields}], prompt=_ENCODE_PROMPT)
        )
    loader = DataLoader(
        _ModalityRows(rows), batch_size=1, collate_fn=_custom_collate_fn
    )

    embeddings = _instruct_encode(model, loader)

    assert encode.call_args_list == expected_calls
    resample_audio.assert_not_called()
    assert embeddings.shape == (2, 1)


@pytest.mark.parametrize(
    "metadata",
    [
        pytest.param(
            ModelMeta.create_empty({"modalities": ["text", "image", "audio", "video"]}),
            id="omni",
        ),
        pytest.param(None, id="no-metadata"),
        pytest.param(SimpleNamespace(), id="no-modalities-attribute"),
        pytest.param(SimpleNamespace(modalities=None), id="unset-modalities"),
    ],
)
def test_instruct_encoder_preserves_supported_modalities(
    instruct_encoder, resample_audio, metadata
) -> None:
    model, encode = instruct_encoder
    model.mteb_model_meta = metadata
    row = {
        "text": "caption",
        "image": "image-placeholder",
        "audio": {"array": [0.5], "sampling_rate": 16_000},
        "video": _StubDecoder(4, seconds=1.0),
        "id": "sample",
    }
    loader = DataLoader(_ModalityRows([row]), collate_fn=_custom_collate_fn)

    embeddings = _instruct_encode(model, loader)

    encode.assert_called_once()
    (sample,) = encode.call_args.args[0]
    assert encode.call_args.kwargs == {"prompt": _ENCODE_PROMPT}
    assert sample == {
        "text": "caption",
        "image": "image-placeholder",
        "audio": {"array": np.array([0.5]), "sampling_rate": 16_000},
        "video": _VIDEO_INPUT,
    }
    resample_audio.assert_called_once()
    assert embeddings.shape == (1, 1)
