from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from huggingface_hub import snapshot_download
from packaging.version import Version
from tqdm.auto import tqdm

from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import AudioCollator
from mteb.models.model_meta import ModelMeta, ScoringFunction

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import Array, BatchedInput, PromptType
    from mteb.types._encoder_io import AudioInput, TextInput

_VIBE_EMBED_CITATION = r"""
@misc{ranjan_vibe-embed_2026,
  author = {Ranjan, Divieleisch},
  doi = {10.5281/zenodo.25727400},
  month = {dec},
  publisher = {Zenodo},
  title = {vibe-embed v1.3: Open CPU Text-to-Music Retrieval Model (ONNX, Evaluation Tables, and Parity Vectors)},
  url = {https://doi.org/10.5281/zenodo.25727400},
  year = {2026},
}
"""

_VIBE_EMBED_LANGUAGES = [
    "eng-Latn",
    "spa-Latn",
    "deu-Latn",
    "fra-Latn",
    "por-Latn",
    "jpn-Jpan",
    "msa-Latn",
    "ind-Latn",
]

_VIBE_SR = 32_000
_VIBE_WIN_SAMPLES = 10 * _VIBE_SR
_VIBE_MIN_LAST_SAMPLES = 2 * _VIBE_SR
_VIBE_MAX_TOKENS = 256


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _split_audio_windows(wave: np.ndarray) -> list[np.ndarray]:
    """Split 32 kHz mono audio into non-overlapping 10 s windows, keeping a shorter last window if >= 2 s."""
    n = len(wave)
    windows: list[np.ndarray] = []
    for start in range(0, max(n, 1), _VIBE_WIN_SAMPLES):
        end = min(start + _VIBE_WIN_SAMPLES, n)
        if end - start >= _VIBE_MIN_LAST_SAMPLES or start == 0:
            windows.append(wave[start:end])
    return [w for w in windows if len(w) > 0]


class VibeEmbedOnnxWrapper(AbsEncoder):
    """ONNX wrapper for Divi19/vibe-embed (v1.3)."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        student: str = "mn20_as",
        text_dir: str = "v1.3",
        audio_window_batch_size: int = 8,
        **kwargs: Any,
    ) -> None:
        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.revision = revision
        self.student = student
        self.text_dir = text_dir
        self.audio_window_batch_size = audio_window_batch_size

        use_int8_text = Version(ort.__version__) >= Version("1.28")
        text_file = (
            "text/text_encoder_int8.onnx"
            if use_int8_text
            else "text/text_encoder.onnx"
        )
        prefix = f"{text_dir}/" if text_dir else ""

        allow_patterns = [
            "config.json",
            f"{student}/audio_encoder_int8.onnx",
            f"{prefix}{text_file}",
            f"{prefix}{text_file}.data",
            f"{prefix}text/tokenizer/*",
        ]
        model_dir = Path(
            snapshot_download(
                repo_id=model_name,
                revision=revision,
                allow_patterns=allow_patterns,
            )
        )

        with (model_dir / "config.json").open(encoding="utf-8") as f:
            config = json.load(f)

        self.sampling_rate = int(config["audio"]["sample_rate"])
        self.text_prompt = str(config["text"]["prompt"])

        providers = ["CPUExecutionProvider"]
        if (
            device
            and device.startswith("cuda")
            and "CUDAExecutionProvider" in ort.get_available_providers()
        ):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        self.audio_session = ort.InferenceSession(
            str(model_dir / student / "audio_encoder_int8.onnx"),
            providers=providers,
        )
        self.audio_input_name = self.audio_session.get_inputs()[0].name

        self.text_session = ort.InferenceSession(
            str(model_dir / f"{prefix}{text_file}"),
            providers=providers,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir / f"{prefix}text" / "tokenizer"),
            padding_side="left",
            local_files_only=True,
        )

    def _run_audio_batch(self, batch: np.ndarray) -> np.ndarray:
        outputs = self.audio_session.run(
            None, {self.audio_input_name: np.ascontiguousarray(batch, dtype=np.float32)}
        )
        return _l2_normalize(outputs[0])

    def _embed_single_audio(self, wave: np.ndarray) -> np.ndarray:
        windows = _split_audio_windows(np.asarray(wave, dtype=np.float32).reshape(-1))
        if not windows:
            raise ValueError("Cannot embed empty audio clip.")

        full_windows = [w for w in windows if len(w) == _VIBE_WIN_SAMPLES]
        short_windows = [w for w in windows if len(w) != _VIBE_WIN_SAMPLES]

        vectors: list[np.ndarray] = []
        for i in range(0, len(full_windows), self.audio_window_batch_size):
            batch = np.stack(full_windows[i : i + self.audio_window_batch_size])
            vectors.append(self._run_audio_batch(batch))
        for short_win in short_windows:
            vectors.append(self._run_audio_batch(short_win[None]))

        return _l2_normalize(np.concatenate(vectors, axis=0).mean(axis=0))

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        inputs.collate_fn = AudioCollator(target_sampling_rate=self.sampling_rate)
        all_embeddings: list[np.ndarray] = []
        for batch in tqdm(
            inputs, disable=not show_progress_bar, desc="Encoding audio"
        ):
            for audio in batch["audio"]:
                all_embeddings.append(self._embed_single_audio(audio["array"]))
        return np.stack(all_embeddings, axis=0).astype(np.float32)

    def get_text_embeddings(
        self,
        inputs: DataLoader[TextInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        all_embeddings: list[np.ndarray] = []
        for batch in tqdm(
            inputs, disable=not show_progress_bar, desc="Encoding text"
        ):
            texts = [self.text_prompt + text for text in batch["text"]]
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=_VIBE_MAX_TOKENS,
                return_tensors="np",
            )
            outputs = self.text_session.run(
                None,
                {
                    "input_ids": encoded["input_ids"].astype(np.int64),
                    "attention_mask": encoded["attention_mask"].astype(np.int64),
                },
            )
            all_embeddings.append(_l2_normalize(outputs[0]))
        return np.vstack(all_embeddings).astype(np.float32)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        text_embeddings = None
        audio_embeddings = None

        if "text" in inputs.dataset.features:
            text_embeddings = self.get_text_embeddings(inputs, **kwargs)
        if "audio" in inputs.dataset.features:
            audio_embeddings = self.get_audio_embeddings(inputs, **kwargs)

        if text_embeddings is not None and audio_embeddings is not None:
            if len(text_embeddings) != len(audio_embeddings):
                raise ValueError(
                    "The number of texts and audios must have the same length."
                )
            return _l2_normalize(text_embeddings + audio_embeddings)
        if text_embeddings is not None:
            return text_embeddings
        if audio_embeddings is not None:
            return audio_embeddings
        raise ValueError("No supported text or audio inputs found in dataset.")


class VibeEmbedTeacherWrapper(AbsEncoder):
    """Wrapper for Divi19/vibe-embed-teacher (LCO-Embedding-Omni-7B + LoRA joined with e5-omni-7B)."""

    def __init__(
        self,
        model_name: str,
        revision: str | None = None,
        device: str | None = None,
        low_memory: bool | None = None,
        audio_batch: int = 4,
        text_batch: int = 64,
        **kwargs: Any,
    ) -> None:
        self.model_name = model_name
        self.revision = revision

        model_dir = Path(
            snapshot_download(
                repo_id=model_name,
                revision=revision,
            )
        )
        module_path = model_dir / "vibe_teacher.py"
        spec = importlib.util.spec_from_file_location("_vibe_teacher", module_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load vibe_teacher.py from {module_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.teacher = module.VibeTeacher(
            str(model_dir),
            device=device,
            low_memory=low_memory,
            audio_batch=audio_batch,
            text_batch=text_batch,
        )
        self.sampling_rate = int(self.teacher.sr)
        self.min_samples = int(self.teacher.cfg["min_window_s"] * self.sampling_rate)

    def get_audio_embeddings(
        self,
        inputs: DataLoader[AudioInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        inputs.collate_fn = AudioCollator(
            target_sampling_rate=self.sampling_rate,
            min_samples=self.min_samples,
        )
        songs: list[np.ndarray] = []
        for batch in tqdm(
            inputs, disable=not show_progress_bar, desc="Loading audio for teacher"
        ):
            for audio in batch["audio"]:
                songs.append(np.asarray(audio["array"], dtype=np.float32).reshape(-1))
        return np.asarray(self.teacher.embed_songs(songs), dtype=np.float32)

    def get_text_embeddings(
        self,
        inputs: DataLoader[TextInput],
        show_progress_bar: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        texts: list[str] = []
        for batch in tqdm(
            inputs, disable=not show_progress_bar, desc="Loading text for teacher"
        ):
            texts.extend(batch["text"])
        return np.asarray(self.teacher.embed_texts(texts), dtype=np.float32)

    def encode(
        self,
        inputs: DataLoader[BatchedInput],
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        prompt_type: PromptType | None = None,
        **kwargs: Any,
    ) -> Array:
        text_embeddings = None
        audio_embeddings = None

        if "text" in inputs.dataset.features:
            text_embeddings = self.get_text_embeddings(inputs, **kwargs)
        if "audio" in inputs.dataset.features:
            audio_embeddings = self.get_audio_embeddings(inputs, **kwargs)

        if text_embeddings is not None and audio_embeddings is not None:
            if len(text_embeddings) != len(audio_embeddings):
                raise ValueError(
                    "The number of texts and audios must have the same length."
                )
            return _l2_normalize(text_embeddings + audio_embeddings)
        if text_embeddings is not None:
            return text_embeddings
        if audio_embeddings is not None:
            return audio_embeddings
        raise ValueError("No supported text or audio inputs found in dataset.")


vibe_embed_v1_3 = ModelMeta(
    loader=VibeEmbedOnnxWrapper,
    name="Divi19/vibe-embed",
    revision="85ea0ccbce16e6c89a69b2f4f04825f3f9e72f7c",
    release_date="2026-12-28",
    languages=_VIBE_EMBED_LANGUAGES,
    n_parameters=613_646_512,
    n_embedding_parameters=155_309_056,
    memory_usage_mb=699,
    max_tokens=_VIBE_MAX_TOKENS,
    embed_dim=512,
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["ONNX"],
    reference="https://doi.org/10.5281/zenodo.25727400",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets=set(),
    modalities=["audio", "text"],
    model_type=["dense"],
    citation=_VIBE_EMBED_CITATION,
    extra_requirements_groups=["onnxruntime>=1.18.0"],
)

vibe_embed_teacher = ModelMeta(
    loader=VibeEmbedTeacherWrapper,
    name="Divi19/vibe-embed-teacher",
    revision="53c0021ef0f18639477e427633e8d37722e4f487",
    release_date="2026-12-28",
    languages=_VIBE_EMBED_LANGUAGES,
    n_parameters=17_863_627_776,
    n_embedding_parameters=1_089_994_752,
    memory_usage_mb=34_079,
    max_tokens=32_768,
    embed_dim=512,
    # Adapter, combine weights, and wrapper code are Apache-2.0; base models keep their own licenses.
    license="apache-2.0",
    open_weights=True,
    public_training_code=None,
    public_training_data=None,
    framework=["PyTorch", "Transformers", "safetensors"],
    reference="https://huggingface.co/Divi19/vibe-embed-teacher",
    similarity_fn_name=ScoringFunction.COSINE,
    use_instructions=True,
    training_datasets={
        # Inherited from Haon-Chen/e5-omni-7B base model
        "MSRVTTV2T",
        "MSRVTTT2V",
        "AudioCapsT2ARetrieval",
    },
    adapted_from="LCO-Embedding/LCO-Embedding-Omni-7B",
    modalities=["audio", "text"],
    model_type=["dense"],
    citation=_VIBE_EMBED_CITATION,
    extra_requirements_groups=["peft>=0.14.0", "transformers>=5.0.0"],
)
