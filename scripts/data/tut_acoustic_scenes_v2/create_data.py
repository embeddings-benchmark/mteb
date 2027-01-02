"""Creates the data of TUTAcousticScenes.v2.

Takes the labels from the file names ([scene]-[city]-[location]-[segment]-[device].wav), because `scene_label` and
`identifier` belong to other clips in the old revision. Also applies the official split: in the development dataset,
all locations with a number of 203 or higher are in the test set.
"""

from pathlib import Path

from datasets import Audio, DatasetDict, load_dataset

REPO = "mteb/tut-acoustic-scenes-mini"
OLD_REVISION = "fe74de34b726995a39971faeb83491480ca1886e"
FIRST_TEST_LOCATION = 203


def create_dataset() -> DatasetDict:
    ds = load_dataset(REPO, revision=OLD_REVISION, split="train")
    ds = ds.cast_column("audio", Audio(decode=False))
    columns = ds.column_names
    names = [Path(path).name.split("-") for path in ds.flatten()["audio.path"]]

    ds = ds.remove_columns(["scene_label", "identifier"])
    ds = ds.add_column("scene_label", [name[0] for name in names])
    ds = ds.add_column("identifier", [f"{name[1]}-{name[2]}" for name in names])
    ds = ds.select_columns(columns).cast_column("audio", Audio())

    is_test = [int(name[2]) >= FIRST_TEST_LOCATION for name in names]
    return DatasetDict(
        train=ds.select([i for i, test in enumerate(is_test) if not test]),
        test=ds.select([i for i, test in enumerate(is_test) if test]),
    )


if __name__ == "__main__":
    create_dataset().push_to_hub(REPO)
