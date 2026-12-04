"""Read media files out of archives (zip, tar) that live in a Hugging Face dataset repository.

Some upstream benchmarks ship their clips only as one archive next to the annotations, so `load_dataset`
cannot see them. These helpers extract the wanted members into a cache folder and return local paths that
can be cast to `datasets.Video` / `datasets.Image`.
"""

from __future__ import annotations

import tarfile
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _cache_dir(repo_id: str, revision: str) -> Path:
    from huggingface_hub import constants

    path = (
        Path(constants.HF_HOME)
        / "mteb_archives"
        / repo_id.replace("/", "--")
        / revision
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def extract_zip_members(
    repo_id: str,
    revision: str,
    filename: str,
    members: list[str],
    *,
    remote: bool = False,
    max_workers: int = 8,
) -> dict[str, str]:
    """Extract `members` of a zip in a dataset repo and return {member: local path}.

    Args:
        repo_id: The dataset repository.
        revision: The commit hash of the repository.
        filename: Path of the zip inside the repository.
        members: Names of the files inside the zip.
        remote: Read the members with range requests instead of downloading the whole zip.
            Use it for archives far larger than the part that is needed.
        max_workers: Number of parallel readers for `remote`.

    Returns:
        A mapping from each member name to the path of its extracted copy.
    """
    root = _cache_dir(repo_id, revision)
    out = {m: root / m for m in members}
    todo = [m for m in members if not out[m].exists()]
    if todo and remote:
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem()
        local = threading.local()

        def read(member: str) -> None:
            if not hasattr(local, "zip"):
                handle = fs.open(f"datasets/{repo_id}@{revision}/{filename}", "rb")
                local.zip = zipfile.ZipFile(handle)
            target = root / member
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(local.zip.read(member))
            tmp.rename(target)

        with ThreadPoolExecutor(max_workers) as pool:
            list(pool.map(read, todo))
    elif todo:
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(
            repo_id, filename, repo_type="dataset", revision=revision
        )
        with zipfile.ZipFile(archive) as z:
            for member in todo:
                z.extract(member, root)
    return {m: str(p) for m, p in out.items()}


def list_zip_members(repo_id: str, revision: str, filename: str) -> list[str]:
    """List the member names of a zip in a dataset repo by reading only its central directory."""
    from huggingface_hub import HfFileSystem

    with HfFileSystem().open(
        f"datasets/{repo_id}@{revision}/{filename}", "rb"
    ) as handle:
        return zipfile.ZipFile(handle).namelist()


def extract_tar_members(
    repo_id: str,
    revision: str,
    filename: str,
    members: list[str],
) -> dict[str, str]:
    """Extract `members` of a tar in a dataset repo and return {member: local path}.

    A tar has no index, so the whole archive is downloaded (once, into the Hub cache) and scanned.
    """
    root = _cache_dir(repo_id, revision)
    out = {m: root / m for m in members}
    todo = {m for m in members if not out[m].exists()}
    if todo:
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(
            repo_id, filename, repo_type="dataset", revision=revision
        )
        with tarfile.open(archive) as tar:
            for info in tar:
                if info.name in todo:
                    tar.extract(info, root, filter="data")
                    todo.discard(info.name)
                    if not todo:
                        break
    missing = [m for m, p in out.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} members not in {filename}, e.g. {missing[:3]}"
        )
    return {m: str(p) for m, p in out.items()}
