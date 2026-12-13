"""Print the public datasets that are new or changed compared to a base branch.

The output is meant to be evaluated by a shell. Usage:
python -m scripts.tools.extract_datasets [base_branch]
"""

import argparse
import logging

from scripts.tools.registry_snapshot import snapshot_base_and_head

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DUMP_DATASETS = """
import json
import mteb
from mteb.abstasks.aggregated_task import AbsTaskAggregate

tasks = mteb.get_tasks(exclude_superseded=False, exclude_private=False, exclude_beta=False)
print(json.dumps([
    (task.metadata.dataset["path"], task.metadata.dataset["revision"])
    for task in tasks
    if not isinstance(task, AbsTaskAggregate) and task.metadata.is_public
]))
"""


def extract_datasets(base_branch: str) -> list[tuple[str, str]]:
    """Dataset (path, revision) pairs of the current checkout that the base branch does not use."""
    base, head = snapshot_base_and_head(base_branch, DUMP_DATASETS)
    return sorted({tuple(d) for d in head} - {tuple(d) for d in base})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "base_branch",
        nargs="?",
        default="main",
        help="Base branch to compare changes with",
    )
    return parser.parse_args()


if __name__ == "__main__":
    datasets = extract_datasets(parse_args().base_branch)
    logger.info(f"Found {len(datasets)} new or changed datasets.")

    revisions = ",".join(f"{path}:{revision}" for path, revision in datasets)
    # "__EMPTY__" keeps the test module from falling back to the full dataset sweep
    print(f'export CUSTOM_DATASET_REVISIONS="{revisions or "__EMPTY__"}"')
