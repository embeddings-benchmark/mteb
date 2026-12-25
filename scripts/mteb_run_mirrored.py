"""`mteb run` with the local Hub-URL clip mirror installed (see hf_url_mirror.py).

Same arguments as the `mteb` CLI:  python scripts/mteb_run_mirrored.py run -m MODEL -t TASK ...
If HF_URL_MIRROR names an existing directory, clips found there are read from disk instead of one Hub request per clip
(no 429 rate limit, same bytes, same scores); clips not in the mirror are fetched as before. Without HF_URL_MIRROR it is the plain CLI.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

mirror = os.environ.get("HF_URL_MIRROR")
if mirror and Path(mirror).is_dir():
    import hf_url_mirror

    print(f"URL mirror {mirror}: patched {hf_url_mirror.install(mirror)} decoders", flush=True)
elif mirror:
    print(f"URL mirror {mirror} does not exist; fetching clips from the Hub", flush=True)

from mteb.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "mteb"
    main()
