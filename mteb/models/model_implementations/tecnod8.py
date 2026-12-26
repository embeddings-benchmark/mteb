"""Tecnod8-embed-v0.1 MTEB adapter for Apple Silicon and Linux x86-64 CPUs."""

from __future__ import annotations

import hashlib
import platform
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from mteb.models.model_implementations.topk_embed_v1 import (
    TOPK_EMBED_V1_SOURCE_DATASETS,
)
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.types import PromptType

if TYPE_CHECKING:
    from tecnod8_embed.engine import Engine

    from mteb.abstasks.task_metadata import TaskMetadata
    from mteb.types import (
        CorpusDatasetType,
        EncodeKwargs,
        QueryDatasetType,
        RetrievalOutputType,
        TopRankedDocumentsType,
    )

NAME = "Ravionhf/Tecnod8-embed-v0.1"
REVISION = "8e01cf8022f0179b3e4ad8507340149b64f5054c"
TOPK = ("topk-io/topk-embed-v1-small", "e54485ebab921f2c18c4d092b3f4c40dcca26781")
QWEN = ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8")
FILES = [
    "alignment.safetensors",
    "qwen4/tokens.safetensors",
    *(f"qwen4/layer{i}.safetensors" for i in range(6)),
]


def _download(name: str, revision: str, root: Path) -> None:
    from huggingface_hub import hf_hub_download

    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Expected a public Hub commit")
    for path, (repo, rev), upstream in [
        *((file, (name, revision), file) for file in FILES),
        ("context/model.safetensors", TOPK, "model.safetensors"),
        ("context/tokenizer.json", TOPK, "tokenizer.json"),
        ("context/config.json", TOPK, "config.json"),
        ("qwen4/tokenizer.json", QWEN, "tokenizer-compat/tokenizer.json"),
    ]:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(
            Path(hf_hub_download(repo, upstream, revision=rev)).absolute()
        )


def _check_runtime(device: str | None) -> None:
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12):
        raise RuntimeError("Tecnod8 requires CPython 3.12")
    if sys.platform == "linux" and platform.machine() == "x86_64":
        libc, version = platform.libc_ver()
        match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)*", version)
        if libc != "glibc" or not match or tuple(map(int, match.groups())) < (2, 35):
            raise RuntimeError("Tecnod8 on Linux x86-64 requires glibc 2.35 or newer")
        if device is not None and str(device) != "cpu":
            raise ValueError("Tecnod8 on Linux supports device='cpu' only")
    elif (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and int(platform.mac_ver()[0].split(".")[0] or "0") >= 14
    ):
        if device is not None and str(device) not in {"mps", "mlx"}:
            raise ValueError("Tecnod8 on Apple Silicon supports 'mps' or 'mlx'")
    else:
        raise RuntimeError(
            "Tecnod8 requires Apple Silicon with macOS 14+ or Linux x86-64 with glibc 2.35+"
        )


class Tecnod8Search:
    """Search page images with text queries, optionally using accompanying transcripts."""

    def __init__(
        self,
        model_name: str = NAME,
        *,
        revision: str = REVISION,
        device: str | None = None,
        image_only: bool = False,
    ) -> None:
        _check_runtime(device)
        if model_name != NAME:
            raise ValueError(f"Expected {NAME}")
        self.name, self.revision, self.image_only = model_name, revision, image_only
        self.backend: Engine | None = None
        self.gallery: tuple[Any, ...] | None = None
        self.mount: TemporaryDirectory[str] | None = None

    def index(
        self,
        corpus: CorpusDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        encode_kwargs: EncodeKwargs,
        num_proc: int | None = None,
        document_prompt_type: PromptType | None = PromptType.document,
        **kwargs: Any,
    ) -> None:
        """Prepare one complete page gallery and retain its cache across query languages."""
        self.gallery = None
        if "image" not in corpus.column_names:
            raise ValueError("Tecnod8 requires a page image for each document")
        ids = list(corpus.select_columns(["id"])["id"])
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("Expected unique document IDs")
        if self.backend is None:
            from tecnod8_embed.engine import Engine

            self.mount = TemporaryDirectory(prefix="tecnod8-weights-")
            _download(self.name, self.revision, Path(self.mount.name))
            self.backend = Engine(Path(self.mount.name))
        images = corpus.select_columns(["image"])["image"]
        texts = (
            None
            if self.image_only or "text" not in corpus.column_names
            else [s or "" for s in corpus.select_columns(["text"])["text"]]
        )
        scope = task_metadata.name, hf_split, hf_subset
        key = (
            scope[:2],
            corpus._fingerprint,
            hashlib.sha256(repr(ids).encode()).digest(),
        )
        self.gallery = scope, images, texts, ids, key

    def search(
        self,
        queries: QueryDatasetType,
        *,
        task_metadata: TaskMetadata,
        hf_split: str,
        hf_subset: str,
        top_k: int,
        encode_kwargs: EncodeKwargs,
        top_ranked: TopRankedDocumentsType | None = None,
        num_proc: int | None = None,
        query_prompt_type: PromptType | None = PromptType.query,
        **kwargs: Any,
    ) -> RetrievalOutputType:
        """Rank the indexed gallery for every text query."""
        if "text" not in queries.column_names:
            raise ValueError("Tecnod8 requires text queries")
        if (
            self.backend is None
            or self.gallery is None
            or self.gallery[0]
            != (
                task_metadata.name,
                hf_split,
                hf_subset,
            )
        ):
            raise ValueError("Index the current corpus first")
        if top_ranked is not None or top_k < 1:
            raise ValueError("Only full-gallery retrieval is supported")
        _, images, texts, ids, key = self.gallery
        qids = list(queries["id"])
        if len(set(qids)) != len(qids):
            raise ValueError("Duplicate query IDs")
        if not qids:
            return {}
        rows = self.backend.search(
            list(queries["text"]),
            images,
            texts,
            ids=ids,
            limit=min(top_k, len(ids)),
            key=key,
        )
        return {
            q: {r["id"]: r["score"] for r in row}
            for q, row in zip(qids, rows, strict=True)
        }


tecnod8_embed_v01 = ModelMeta(
    name="Ravionhf/Tecnod8-embed-v0.1",
    revision=REVISION,
    loader=Tecnod8Search,
    n_parameters=2_991_364_352,
    n_embedding_parameters=1_016_659_968,
    max_tokens=768,
    memory_usage_mb=None,
    embed_dim=256,
    model_type=["hybrid", "late-interaction"],
    modalities=["text", "image"],
    output_dtypes=None,
    similarity_fn_name=ScoringFunction.CUSTOM,
    use_instructions=False,
    framework=["NumPy", "safetensors"],
    languages=[
        "eng-Latn",
        "asm-Beng",
        "ben-Beng",
        "brx-Deva",
        "doi-Deva",
        "gom-Deva",
        "guj-Gujr",
        "hin-Deva",
        "kan-Knda",
        "kas-Arab",
        "mai-Deva",
        "mal-Mlym",
        "mar-Deva",
        "mni-Mtei",
        "npi-Deva",
        "ory-Orya",
        "pan-Guru",
        "san-Deva",
        "sat-Olck",
        "snd-Deva",
        "tam-Taml",
        "tel-Telu",
        "urd-Arab",
    ],
    training_datasets=set(TOPK_EMBED_V1_SOURCE_DATASETS),
    release_date="2026-12-26",
    license="https://huggingface.co/Ravionhf/Tecnod8-embed-v0.1/blob/8e01cf8022f0179b3e4ad8507340149b64f5054c/README.md#terms-and-attribution",
    open_weights=True,
    public_training_code=None,
    public_training_data=False,
    extra_requirements_groups=[
        (
            "tecnod8-embed==0.1.0; sys_platform == 'darwin' and platform_machine == 'arm64' "
            "and implementation_name == 'cpython' and python_version == '3.12'"
        ),
        (
            "tecnod8-embed==0.1.1; sys_platform == 'linux' and platform_machine == 'x86_64' "
            "and implementation_name == 'cpython' and python_version == '3.12'"
        ),
    ],
)
