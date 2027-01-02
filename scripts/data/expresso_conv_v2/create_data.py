"""Creates the data of ExpressoConv.v2.

In the old revision, clips of one conversation are in both train and test. This splits the same clips by conversation.
The ids are [conversation]-[speaker]_[style]_[segment].
"""

from datasets import DatasetDict, concatenate_datasets, load_dataset
from sklearn.model_selection import StratifiedGroupKFold

REPO = "mteb/expresso-conv-mini"
OLD_REVISION = "fcb3c426f790493d4df74a9cf4d3109641e4de26"


def create_dataset() -> DatasetDict:
    old = load_dataset(REPO, revision=OLD_REVISION)
    ds = concatenate_datasets([old[split] for split in ("train", "dev", "test")])
    conversations = [clip_id.rsplit("-", 1)[0] for clip_id in ds["id"]]
    folds = StratifiedGroupKFold(n_splits=2)
    train, test = next(folds.split(conversations, ds["style"], conversations))
    return DatasetDict(train=ds.select(train), test=ds.select(test))


if __name__ == "__main__":
    create_dataset().push_to_hub(REPO, create_pr=True)
