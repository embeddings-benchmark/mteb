"""Local mirror for the video/image URLs that the Cinematic tasks read from the Hugging Face Hub.

Several tasks (CameraBench, CHAI, CineCap) store `https://huggingface.co/datasets/<repo>/resolve/<rev>/<file>` in a Video column, so
every run fetches every clip over HTTP, one request per clip. With many array elements that hits the account's 429 rate limit and
cannot run offline. `install(mirror_dir)` makes datasets open those URLs from `<mirror_dir>` when the file is there; `url_to_path`
gives the local path for a URL. Bytes are identical to the Hub's, so scores do not change.
"""
import hashlib
import os
import re
from pathlib import Path

_HF = re.compile(r"^https://huggingface\.co/datasets/")


def url_to_path(url: str, mirror_dir) -> Path:
    h = hashlib.sha1(url.encode()).hexdigest()
    ext = os.path.splitext(url.split("?")[0])[1][:8]
    return Path(mirror_dir) / h[:2] / f"{h}{ext}"


def install(mirror_dir) -> int:
    """Patch datasets' Video and Image decoders. Returns the number of patched modules."""
    import datasets.features.image as dimg
    import datasets.features.video as dvid

    n = 0
    for mod in (dvid, dimg):
        orig = getattr(mod, "xopen", None)
        if orig is None or getattr(orig, "_hf_url_mirror", False):
            continue

        def make(orig):
            def xopen(path, mode="r", *a, **k):
                if isinstance(path, str) and _HF.match(path):
                    local = url_to_path(path, mirror_dir)
                    if local.exists():
                        return open(local, mode)
                return orig(path, mode, *a, **k)
            xopen._hf_url_mirror = True
            return xopen

        mod.xopen = make(orig)
        n += 1
    return n
