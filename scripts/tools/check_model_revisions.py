"""Check that the revisions pinned by new or changed models exist on the Hugging Face Hub.

Usage: python -m scripts.tools.check_model_revisions [base_branch]
"""

import argparse
import logging
import re
import sys

from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

from scripts.tools.registry_snapshot import snapshot_base_and_head

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Other revisions (e.g. API model versions) do not refer to a commit on the Hub
COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
DUMP_REVISIONS = (
    "import json; from mteb.models.get_model_meta import MODEL_REGISTRY; "
    "print(json.dumps({name: meta.revision for name, meta in MODEL_REGISTRY.items()}))"
)


def check_revision(api: HfApi, model_name: str, revision: str) -> str | None:
    """Return an error message if the revision can't be found on the Hub."""
    try:
        api.model_info(model_name, revision=revision)
    except RepositoryNotFoundError:
        return f"{model_name}: repository not found on the Hub"
    except RevisionNotFoundError:
        return f"{model_name}: revision {revision} not found on the Hub"
    return None


def main(base_branch: str) -> int:
    base, head = snapshot_base_and_head(base_branch, DUMP_REVISIONS)
    changed = {
        name: revision
        for name, revision in head.items()
        if name not in base or base[name] != revision
    }
    if not changed:
        logger.info("No new or changed model revisions.")
        return 0

    api = HfApi()
    errors = []
    for name, revision in sorted(changed.items()):
        if revision is None or not COMMIT_SHA.fullmatch(revision):
            logger.info(f"Skipping {name}: {revision!r} is not a commit SHA")
            continue
        logger.info(f"Checking {name}@{revision}")
        if error := check_revision(api, name, revision):
            errors.append(error)

    for error in errors:
        logger.error(error)
    return int(bool(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "base_branch",
        nargs="?",
        default="main",
        help="Base branch to compare changes with",
    )
    sys.exit(main(parser.parse_args().base_branch))
