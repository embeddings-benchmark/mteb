from unittest.mock import patch

import pytest
from datasets import Dataset, DatasetDict

import mteb
from mteb.abstasks.retrieval_dataset_loaders import RetrievalDatasetLoader


@pytest.mark.parametrize(
    "task",
    [
        mteb.get_task("DiaBlaBitextMining", hf_subsets=["fr-en"]),
        mteb.get_task("AmazonCounterfactualClassification", hf_subsets=["en"]),
        mteb.get_task("WikiClusteringP2P", hf_subsets=["bs"]),
        mteb.get_task("MultiEURLEXMultilabelClassification", hf_subsets=["en"]),
        mteb.get_task("OpusparcusPC", hf_subsets=["en"]),
        mteb.get_task("STS17MultilingualVisualSTS", hf_subsets=["en-en"]),
    ],
)
def test_multilingual_load_data(task):
    dummy_dataset = DatasetDict({"test": Dataset.from_dict({"text": ["test"]})})

    with patch("mteb.abstasks.abstask.load_dataset") as mock_load:
        mock_load.return_value = dummy_dataset
        task.load_data()

    assert mock_load.called
    assert task.dataset is not None
    assert len(task.dataset) == 1


@pytest.mark.parametrize(
    "task",
    [
        mteb.get_task("MIRACLRetrievalHardNegatives", languages=["eng"]),
    ],
)
def test_multilingual_retrieval_load_data(task):
    dummy_split = {
        "corpus": Dataset.from_dict({"id": ["d1"], "text": ["doc"]}),
        "queries": Dataset.from_dict({"id": ["q1"], "text": ["query"]}),
        "relevant_docs": {"q1": {"d1": 1}},
        "top_ranked": None,
    }

    with patch("mteb.abstasks.retrieval.RetrievalDatasetLoader.load") as mock_load:
        mock_load.return_value = dummy_split
        task.load_data()

    assert mock_load.called
    assert task.dataset is not None
    assert len(task.dataset) == 1


@pytest.mark.parametrize("cached", [True, False])
def test_top_ranked_when_the_hub_does_not_answer(cached, caplog):
    """`datasets` then lists only "default" for a cached dataset."""
    data = {
        "default": {"query-id": ["q1"], "corpus-id": ["d1"], "score": [1]},
        "corpus": {"_id": ["d1"], "text": ["doc"]},
        "queries": {"_id": ["q1"], "text": ["query"]},
    }
    if cached:
        data["top_ranked"] = {"query-id": ["q1"], "corpus-ids": [["d1"]]}

    def split_names(path, revision, config_name):
        if config_name not in data:
            raise ValueError(f"Couldn't find cache for config '{config_name}'")
        return ["test"]

    loaders = "mteb.abstasks.retrieval_dataset_loaders"
    with (
        patch(f"{loaders}.get_dataset_config_names", return_value=["default"]),
        patch(f"{loaders}.get_dataset_split_names", side_effect=split_names),
        patch(
            f"{loaders}.load_dataset",
            side_effect=lambda path, name, **kwargs: Dataset.from_dict(data[name]),
        ),
    ):
        split = RetrievalDatasetLoader("mteb/dummy", "main").load()

    assert split["top_ranked"] == ({"q1": ["d1"]} if cached else None)
    assert ("'top_ranked' is not cached" in caplog.text) is not cached
