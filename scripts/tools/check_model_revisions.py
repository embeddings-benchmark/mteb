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
    "print(json.dumps({name: (meta.revision, meta.open_weights) "
    "for name, meta in MODEL_REGISTRY.items()}))"
)
# Models whose revision belongs to another repository than their name.
# None marks models whose revision doesn't belong to any repository.
REVISION_REPOS: dict[str, str | None] = {
    "BAAI/bge-visualized-base": "BAAI/bge-visualized",
    "BAAI/bge-visualized-m3": "BAAI/bge-visualized",
    "BrunoHays/embeddinggemma-2-nullspace-audio": "google/embeddinggemma-2",
    "LanguageBind/LanguageBind_Omni": None,  # composed of other LanguageBind models
    "QuanSun/EVA02-CLIP-B-16": "QuanSun/EVA-CLIP",
    "QuanSun/EVA02-CLIP-L-14": "QuanSun/EVA-CLIP",
    "QuanSun/EVA02-CLIP-bigE-14": "QuanSun/EVA-CLIP",
    "QuanSun/EVA02-CLIP-bigE-14-plus": "QuanSun/EVA-CLIP",
    "microsoft/msclap-2022": "microsoft/msclap",
    "microsoft/msclap-2023": "microsoft/msclap",
    "rohan21s/hintweave-cascade": "rohan21s/hintweave",
}


def check_revision(api: HfApi, model_name: str, revision: str) -> str | None:
    """Return an error message if the revision can't be found on the Hub."""
    repo_id = REVISION_REPOS.get(model_name, model_name)
    if repo_id is None:
        logger.info(f"Skipping {model_name}: it has no repository on the Hub")
        return None
    try:
        api.model_info(repo_id, revision=revision)
    except RepositoryNotFoundError:
        return f"{model_name}: repository {repo_id} not found on the Hub"
    except RevisionNotFoundError:
        return f"{model_name}: revision {revision} not found in {repo_id}"
    return None


def main(base_branch: str) -> int:
    base, head = snapshot_base_and_head(base_branch, DUMP_REVISIONS)
    # models without open weights are not loaded from the Hub
    changed = {
        name: revision
        for name, (revision, open_weights) in head.items()
        if open_weights is not False and (name not in base or base[name][0] != revision)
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
